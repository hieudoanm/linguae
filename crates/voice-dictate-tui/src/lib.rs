//! Terminal UI for local dictation: record via microphone, transcribe with
//! whisper.cpp in-process, browse history/dictionary/models/settings.
//! All state lives in the dictate SQLite database; nothing leaves the device.

use std::io;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

use crossterm::{
    event::{self, Event, KeyCode, KeyEvent, KeyEventKind},
    execute,
    terminal::{EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode},
};
use dictate::{audio, store};
use ratatui::{
    Frame, Terminal,
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, List, ListItem, Paragraph, Wrap},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum View {
    Dictate,
    History,
    Dictionary,
    Models,
    Settings,
}

const VIEWS: [View; 5] = [
    View::Dictate,
    View::History,
    View::Dictionary,
    View::Models,
    View::Settings,
];

impl View {
    fn title(self) -> &'static str {
        match self {
            View::Dictate => "Dictate",
            View::History => "History",
            View::Dictionary => "Dictionary",
            View::Models => "Models",
            View::Settings => "Settings",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Task {
    Dictation,
    FileTranscription,
    ModelDownload,
}

struct TaskResult {
    task: Task,
    result: Result<String, String>,
}

/// What the shared text input is currently editing.
#[derive(Clone, Copy, PartialEq, Eq)]
enum EditTarget {
    DictionaryAdd,
    FilePath,
    Language,
}

/// Persisted preferences, mirrored from the `settings` table.
#[derive(Clone)]
struct Prefs {
    model: String,
    language: String,
    translate: bool,
    input_device: Option<String>,
}

struct App {
    view: View,
    db: Option<store::Db>,
    prefs: Prefs,
    models: Vec<&'static str>,
    model_index: usize,
    devices: Vec<audio::InputDevice>,
    // Index into `devices`; usize::MAX means the ffmpeg/platform default.
    device_index: usize,
    dictionary: Vec<String>,
    history: Vec<store::HistoryEntry>,
    history_sel: usize,
    history_pending_delete: Option<i64>,
    dictionary_sel: usize,
    dictionary_pending_delete: Option<String>,
    models_sel: usize,
    settings_sel: usize,
    transcript: String,
    message: String,
    editing: Option<EditTarget>,
    input: String,
    recorder: Option<audio::Recorder>,
    recording_started: Option<Instant>,
    task: Option<Receiver<TaskResult>>,
}

impl App {
    fn new() -> Self {
        let db = match store::Db::open_default() {
            Ok(db) => Some(db),
            Err(e) => {
                eprintln!("warning: cannot open dictate database: {e}");
                None
            }
        };
        let get = |key: &str| {
            db.as_ref()
                .and_then(|db| db.setting_get(key).ok().flatten())
        };
        let prefs = Prefs {
            model: get("model").unwrap_or_else(|| "base".into()),
            language: get("language").unwrap_or_else(|| "auto".into()),
            translate: get("translate").as_deref() == Some("1"),
            input_device: get("input_device"),
        };
        let models: Vec<&'static str> = dictate::known_models().to_vec();
        let model_index = models
            .iter()
            .position(|m| *m == prefs.model)
            .or_else(|| {
                models
                    .iter()
                    .position(|m| *m == "base" && dictate::model_installed(m))
            })
            .or_else(|| models.iter().position(|m| dictate::model_installed(m)))
            .unwrap_or(0);
        let devices = audio::input_devices().unwrap_or_default();
        let device_index = prefs
            .input_device
            .as_deref()
            .and_then(|token| devices.iter().position(|d| d.token == token))
            .unwrap_or(usize::MAX);
        let dictionary = db
            .as_ref()
            .and_then(|db| db.dict_list().ok())
            .unwrap_or_default();
        let history = db
            .as_ref()
            .and_then(|db| db.list_history().ok())
            .unwrap_or_default();
        let mut app = Self {
            view: View::Dictate,
            db,
            prefs,
            models,
            model_index,
            devices,
            device_index,
            dictionary,
            history,
            history_sel: 0,
            history_pending_delete: None,
            dictionary_sel: 0,
            dictionary_pending_delete: None,
            models_sel: model_index,
            settings_sel: 0,
            transcript: String::new(),
            message: "Space: record/stop • Tab: views • q: quit".into(),
            editing: None,
            input: String::new(),
            recorder: None,
            recording_started: None,
            task: None,
        };
        if !dictate::model_installed(app.selected_model()) {
            app.message = format!(
                "Model '{}' is not installed. Open Models and press Enter to download.",
                app.selected_model()
            );
        }
        app
    }

    fn recording(&self) -> bool {
        self.recorder.is_some()
    }

    fn busy(&self) -> bool {
        self.task.is_some()
    }

    fn selected_model(&self) -> &'static str {
        self.models[self.model_index]
    }

    fn input_device(&self) -> Option<&str> {
        (self.device_index != usize::MAX).then(|| self.devices[self.device_index].token.as_str())
    }

    fn save_pref(&self, key: &str, value: &str) {
        if let Some(db) = &self.db {
            if let Err(e) = db.setting_set(key, value) {
                eprintln!("warning: could not save setting {key}: {e}");
            }
        }
    }

    fn start_recording(&mut self) {
        if self.busy() || self.recording() {
            return;
        }
        let model = self.selected_model();
        if !dictate::model_installed(model) {
            self.message =
                format!("Model '{model}' is not installed. Download it in the Models view first.");
            return;
        }
        let wav = temp_wav_path();
        match audio::Recorder::start(&wav, self.input_device()) {
            Ok(recorder) => {
                self.recorder = Some(recorder);
                self.recording_started = Some(Instant::now());
                self.transcript.clear();
                self.message = "Recording… press Space to stop".into();
            }
            Err(e) => self.message = format!("Cannot record: {e}"),
        }
    }

    fn spawn_worker<F>(&mut self, task: Task, job: F)
    where
        F: FnOnce() -> Result<String, String> + Send + 'static,
    {
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let _ = tx.send(TaskResult {
                task,
                result: job(),
            });
        });
        self.task = Some(rx);
    }

    fn stop_recording(&mut self) {
        let Some(recorder) = self.recorder.take() else {
            return;
        };
        self.recording_started = None;
        let model = self.prefs.model.clone();
        let language = self.prefs.language.clone();
        let translate = self.prefs.translate;
        self.spawn_worker(Task::Dictation, move || {
            let wav = recorder.stop()?;
            let opts = dictate::Options {
                model: &model,
                language: &language,
                translate,
                threads: 0,
                quiet: true,
                prompt: dictionary_prompt_now(),
            };
            let result = dictate::transcribe_dictation(&wav, &opts);
            let _ = std::fs::remove_file(&wav);
            result
        });
        self.message = "Transcribing locally…".into();
    }

    fn start_file_transcription(&mut self, path: PathBuf) {
        let model = self.prefs.model.clone();
        let language = self.prefs.language.clone();
        let translate = self.prefs.translate;
        self.spawn_worker(Task::FileTranscription, move || {
            let opts = dictate::Options {
                model: &model,
                language: &language,
                translate,
                threads: 0,
                quiet: true,
                prompt: dictionary_prompt_now(),
            };
            dictate::transcribe_file_to_history(&path, &opts)
        });
        self.message = "Transcribing file locally…".into();
    }

    fn start_model_download(&mut self) {
        let model = self.selected_model();
        if dictate::model_installed(model) {
            self.message = format!("Model '{model}' is already installed.");
            return;
        }
        let name = model.to_owned();
        self.spawn_worker(Task::ModelDownload, move || {
            // Resolving the path downloads the model on first use.
            dictate::download_model(&name)?;
            Ok(format!("Model '{name}' installed."))
        });
        self.message = format!("Downloading model '{model}'…");
    }

    fn poll_task(&mut self) {
        let Some(rx) = &self.task else {
            return;
        };
        let Ok(result) = rx.try_recv() else {
            return;
        };
        self.task = None;
        match (result.task, result.result) {
            (Task::Dictation, Ok(text)) => {
                self.transcript = text;
                self.refresh_db_state();
                self.message = "Dictation saved to history.".into();
            }
            (Task::Dictation, Err(e)) => self.message = format!("Dictation failed: {e}"),
            (Task::FileTranscription, Ok(text)) => {
                self.transcript = text;
                self.refresh_db_state();
                self.message = "File transcription saved to history.".into();
            }
            (Task::FileTranscription, Err(e)) => {
                self.message = format!("Transcription failed: {e}")
            }
            (Task::ModelDownload, Ok(message)) => self.message = message,
            (Task::ModelDownload, Err(e)) => self.message = format!("Download failed: {e}"),
        }
    }

    fn refresh_db_state(&mut self) {
        if let Some(db) = &self.db {
            self.history = db.list_history().unwrap_or_default();
            self.dictionary = db.dict_list().unwrap_or_default();
        }
    }

    fn switch_view(&mut self, delta: isize) {
        let pos = VIEWS.iter().position(|v| *v == self.view).unwrap_or(0) as isize;
        let len = VIEWS.len() as isize;
        self.view = VIEWS[(pos + delta).rem_euclid(len) as usize];
        self.message = format!("{} view", self.view.title());
        if matches!(self.view, View::History | View::Dictionary) {
            self.refresh_db_state();
            self.history_sel = self.history_sel.min(self.history.len().saturating_sub(1));
            self.dictionary_sel = self
                .dictionary_sel
                .min(self.dictionary.len().saturating_sub(1));
        }
    }

    fn cycle_model(&mut self, delta: isize) {
        let len = self.models.len() as isize;
        self.model_index = ((self.model_index as isize) + delta).rem_euclid(len) as usize;
        self.prefs.model = self.selected_model().to_owned();
        self.save_pref("model", &self.prefs.model);
        self.models_sel = self.model_index;
    }

    fn cycle_device(&mut self, delta: isize) {
        // Slot 0 is "system default"; real devices start at index 1 in the UI.
        let slots = self.devices.len() + 1;
        let current = if self.device_index == usize::MAX {
            0
        } else {
            self.device_index + 1
        };
        let next = ((current as isize) + delta).rem_euclid(slots as isize) as usize;
        self.device_index = if next == 0 { usize::MAX } else { next - 1 };
        self.prefs.input_device = self.input_device().map(str::to_owned);
        match &self.prefs.input_device {
            Some(token) => self.save_pref("input_device", token),
            None => {
                if let Some(db) = &self.db {
                    let _ = db.setting_delete("input_device");
                }
            }
        }
    }

    fn submit_edit(&mut self) {
        let Some(target) = self.editing.take() else {
            return;
        };
        let value = self.input.trim().to_owned();
        self.input.clear();
        match target {
            EditTarget::DictionaryAdd => {
                if value.is_empty() {
                    return;
                }
                match self.db.as_ref().map(|db| db.dict_add(&value)) {
                    Some(Ok(true)) => {
                        self.refresh_db_state();
                        self.message = format!("Added '{value}' to dictionary.");
                    }
                    Some(Ok(false)) => {
                        self.message = format!("'{value}' is already in the dictionary.")
                    }
                    Some(Err(e)) => self.message = format!("Dictionary error: {e}"),
                    None => self.message = "No database available.".into(),
                }
            }
            EditTarget::FilePath => {
                if !value.is_empty() {
                    self.start_file_transcription(PathBuf::from(value));
                }
            }
            EditTarget::Language => {
                self.prefs.language = if value.is_empty() {
                    "auto".into()
                } else {
                    value
                };
                self.save_pref("language", &self.prefs.language);
                self.message = "Language saved.".into();
            }
        }
    }
}

/// Loads the dictionary prompt fresh at transcription time so words added
/// mid-session apply to the next run.
fn dictionary_prompt_now() -> Option<String> {
    let words = store::Db::open_default()
        .ok()
        .and_then(|db| db.dict_list().ok())?;
    dictate::dictionary_prompt(&words)
}

fn temp_wav_path() -> PathBuf {
    std::env::temp_dir().join(format!(
        "voice-dictate-tui-{}-{}.wav",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ))
}

fn format_elapsed(started: Instant) -> String {
    let secs = started.elapsed().as_secs();
    format!("{:02}:{:02}", secs / 60, secs % 60)
}

fn preview(text: &str, max: usize) -> String {
    let collapsed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max {
        return collapsed;
    }
    let mut out: String = collapsed.chars().take(max.saturating_sub(1)).collect();
    out.push('…');
    out
}

fn format_timestamp(secs: i64) -> String {
    chrono::DateTime::from_timestamp(secs, 0)
        .map(|dt| dt.format("%Y-%m-%d %H:%M:%S").to_string())
        .unwrap_or_else(|| secs.to_string())
}

pub fn run() -> Result<(), String> {
    enable_raw_mode().map_err(|e| e.to_string())?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen).map_err(|e| e.to_string())?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend).map_err(|e| e.to_string())?;
    let result = app_loop(&mut terminal);
    disable_raw_mode().ok();
    execute!(terminal.backend_mut(), LeaveAlternateScreen).ok();
    terminal.show_cursor().ok();
    result
}

fn app_loop(terminal: &mut Terminal<CrosstermBackend<io::Stdout>>) -> Result<(), String> {
    let mut app = App::new();
    loop {
        terminal
            .draw(|f| draw(f, &app))
            .map_err(|e| e.to_string())?;
        app.poll_task();
        if !event::poll(Duration::from_millis(200)).map_err(|e| e.to_string())? {
            continue;
        }
        let Event::Key(key) = event::read().map_err(|e| e.to_string())? else {
            continue;
        };
        if key.kind == KeyEventKind::Release {
            continue;
        }
        if handle_key(&mut app, key) {
            break;
        }
    }
    Ok(())
}

/// Returns true when the app should exit.
fn handle_key(app: &mut App, key: KeyEvent) -> bool {
    // Text editing captures most keys first.
    if app.editing.is_some() {
        match key.code {
            KeyCode::Esc => {
                app.editing = None;
                app.input.clear();
            }
            KeyCode::Enter => app.submit_edit(),
            KeyCode::Backspace => {
                app.input.pop();
            }
            KeyCode::Char(c) => app.input.push(c),
            _ => {}
        }
        return false;
    }

    match key.code {
        KeyCode::Char('q') | KeyCode::Esc => return true,
        KeyCode::Tab | KeyCode::BackTab => {
            let delta = if key.code == KeyCode::Tab { 1 } else { -1 };
            app.switch_view(delta);
        }
        KeyCode::Char('1') => app.view = View::Dictate,
        KeyCode::Char('2') => app.view = View::History,
        KeyCode::Char('3') => app.view = View::Dictionary,
        KeyCode::Char('4') => app.view = View::Models,
        KeyCode::Char('5') => app.view = View::Settings,
        _ => handle_view_key(app, key),
    }
    false
}

fn handle_view_key(app: &mut App, key: KeyEvent) {
    match app.view {
        View::Dictate => match key.code {
            KeyCode::Char(' ') | KeyCode::Enter if !app.busy() => {
                if app.recording() {
                    app.stop_recording();
                } else {
                    app.start_recording();
                }
            }
            KeyCode::Up => app.cycle_model(-1),
            KeyCode::Down => app.cycle_model(1),
            KeyCode::Char('f') => {
                app.editing = Some(EditTarget::FilePath);
                app.input.clear();
                app.message = "Type a media file path, Enter to transcribe, Esc to cancel.".into();
            }
            _ => {}
        },
        View::History => match key.code {
            KeyCode::Up => {
                app.history_sel = app.history_sel.saturating_sub(1);
                app.history_pending_delete = None;
            }
            KeyCode::Down => {
                app.history_sel = (app.history_sel + 1).min(app.history.len().saturating_sub(1));
                app.history_pending_delete = None;
            }
            KeyCode::Char('x') => {
                let Some(entry) = app.history.get(app.history_sel) else {
                    return;
                };
                if app.history_pending_delete == Some(entry.id) {
                    let id = entry.id;
                    match app.db.as_ref().map(|db| db.remove_history(id)) {
                        Some(Ok(_)) => {
                            app.refresh_db_state();
                            app.history_sel =
                                app.history_sel.min(app.history.len().saturating_sub(1));
                            app.message = "History entry deleted.".into();
                        }
                        Some(Err(e)) => app.message = format!("Delete failed: {e}"),
                        None => app.message = "No database available.".into(),
                    }
                    app.history_pending_delete = None;
                } else {
                    app.history_pending_delete = Some(entry.id);
                    app.message = "Press x again to delete this entry.".into();
                }
            }
            _ => app.history_pending_delete = None,
        },
        View::Dictionary => match key.code {
            KeyCode::Up => {
                app.dictionary_sel = app.dictionary_sel.saturating_sub(1);
                app.dictionary_pending_delete = None;
            }
            KeyCode::Down => {
                app.dictionary_sel =
                    (app.dictionary_sel + 1).min(app.dictionary.len().saturating_sub(1));
                app.dictionary_pending_delete = None;
            }
            KeyCode::Char('a') => {
                app.editing = Some(EditTarget::DictionaryAdd);
                app.input.clear();
                app.message = "Type a word or phrase, Enter to add, Esc to cancel.".into();
            }
            KeyCode::Char('x') => {
                let Some(word) = app.dictionary.get(app.dictionary_sel).cloned() else {
                    return;
                };
                if app.dictionary_pending_delete.as_deref() == Some(word.as_str()) {
                    match app.db.as_ref().map(|db| db.dict_remove(&word)) {
                        Some(Ok(_)) => {
                            app.refresh_db_state();
                            app.dictionary_sel = app
                                .dictionary_sel
                                .min(app.dictionary.len().saturating_sub(1));
                            app.message = format!("Removed '{word}'.");
                        }
                        Some(Err(e)) => app.message = format!("Remove failed: {e}"),
                        None => app.message = "No database available.".into(),
                    }
                    app.dictionary_pending_delete = None;
                } else {
                    app.dictionary_pending_delete = Some(word);
                    app.message = "Press x again to remove this entry.".into();
                }
            }
            _ => app.dictionary_pending_delete = None,
        },
        View::Models => match key.code {
            KeyCode::Up => app.models_sel = app.models_sel.saturating_sub(1),
            KeyCode::Down => app.models_sel = (app.models_sel + 1).min(app.models.len() - 1),
            KeyCode::Enter if !app.busy() => {
                let sel = app.models_sel;
                if sel != app.model_index {
                    app.model_index = sel;
                    app.prefs.model = app.selected_model().to_owned();
                    app.save_pref("model", &app.prefs.model);
                }
                app.start_model_download();
            }
            _ => {}
        },
        View::Settings => match (key.code, key.modifiers) {
            (KeyCode::Up, _) => app.settings_sel = app.settings_sel.saturating_sub(1),
            (KeyCode::Down, _) => app.settings_sel = (app.settings_sel + 1).min(3),
            (KeyCode::Char(' '), _) | (KeyCode::Enter, _) => match app.settings_sel {
                0 => app.cycle_model(1),
                1 => {
                    app.prefs.translate = !app.prefs.translate;
                    app.save_pref("translate", if app.prefs.translate { "1" } else { "0" });
                }
                2 => app.cycle_device(1),
                _ => {
                    app.editing = Some(EditTarget::Language);
                    app.input = app.prefs.language.clone();
                    app.message =
                        "Type a language code (e.g. en, vi) or 'auto', Enter to save.".into();
                }
            },
            (KeyCode::Left, _) => match app.settings_sel {
                0 => app.cycle_model(-1),
                2 => app.cycle_device(-1),
                _ => {}
            },
            (KeyCode::Right, _) => match app.settings_sel {
                0 => app.cycle_model(1),
                2 => app.cycle_device(1),
                _ => {}
            },
            _ => {}
        },
    }
}

fn draw(f: &mut Frame, app: &App) {
    let area = f.area();
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Min(6),
            Constraint::Length(3),
            Constraint::Length(1),
        ])
        .split(area);

    let tabs = VIEWS
        .iter()
        .map(|v| {
            if *v == app.view {
                Span::styled(
                    format!(" {} ", v.title()),
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                )
            } else {
                Span::raw(format!(" {} ", v.title()))
            }
        })
        .collect::<Vec<_>>();
    f.render_widget(Paragraph::new(Line::from(tabs)), rows[0]);

    match app.view {
        View::Dictate => draw_dictate(f, app, rows[1]),
        View::History => draw_history(f, app, rows[1]),
        View::Dictionary => draw_dictionary(f, app, rows[1]),
        View::Models => draw_models(f, app, rows[1]),
        View::Settings => draw_settings(f, app, rows[1]),
    }

    f.render_widget(
        Paragraph::new(app.message.clone())
            .wrap(Wrap { trim: true })
            .block(Block::default().borders(Borders::ALL).title(" Status ")),
        rows[2],
    );
    f.render_widget(Paragraph::new(footer(app.view)), rows[3]);
}

fn footer(view: View) -> Line<'static> {
    let hints = match view {
        View::Dictate => {
            "Space: record/stop • ↑/↓: model • f: transcribe file • Tab: views • q: quit"
        }
        View::History => "↑/↓: select • x: delete • Tab: views • q: quit",
        View::Dictionary => "a: add • ↑/↓: select • x: remove • Tab: views • q: quit",
        View::Models => "↑/↓: select • Enter: use + download • Tab: views • q: quit",
        View::Settings => "↑/↓: row • ←/→/Space: change • Tab: views • q: quit",
    };
    Line::from(hints)
}

fn draw_dictate(f: &mut Frame, app: &App, area: Rect) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(area);

    let model_line = format!(
        "Model: {} ({})",
        app.selected_model(),
        if dictate::model_installed(app.selected_model()) {
            "installed"
        } else {
            "not installed"
        }
    );
    let device_line = format!(
        "Input: {}",
        if app.device_index == usize::MAX {
            "system default".to_owned()
        } else {
            app.devices[app.device_index].label.clone()
        }
    );
    let status = if let Some(started) = app.recording_started {
        format!("● REC {} — press Space to stop", format_elapsed(started))
    } else if app.busy() {
        "Working…".to_owned()
    } else {
        "Idle — press Space to record".to_owned()
    };
    let translate = if app.prefs.translate { "on" } else { "off" };
    f.render_widget(
        Paragraph::new(vec![
            Line::from(model_line),
            Line::from(device_line),
            Line::from(format!("Translate to English: {translate} (Settings view)")),
            Line::from(""),
            Line::from(Span::styled(
                status,
                Style::default()
                    .fg(if app.recording() {
                        Color::Red
                    } else {
                        Color::Green
                    })
                    .add_modifier(Modifier::BOLD),
            )),
        ])
        .block(Block::default().borders(Borders::ALL).title(" Dictation ")),
        cols[0],
    );

    f.render_widget(
        Paragraph::new(if app.transcript.is_empty() {
            "Transcript appears here".to_owned()
        } else {
            app.transcript.clone()
        })
        .wrap(Wrap { trim: true })
        .block(Block::default().borders(Borders::ALL).title(" Transcript ")),
        cols[1],
    );
}

fn draw_history(f: &mut Frame, app: &App, area: Rect) {
    if app.history.is_empty() {
        f.render_widget(
            Paragraph::new("No transcriptions yet. Dictate or transcribe a file.")
                .block(Block::default().borders(Borders::ALL).title(" History ")),
            area,
        );
        return;
    }
    let inner = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(10), Constraint::Min(0)])
        .split(area);
    let items = app
        .history
        .iter()
        .enumerate()
        .map(|(i, e)| {
            ListItem::new(format!(
                "{} {:<16} {:<4} {}",
                if i == app.history_sel { "❯" } else { " " },
                format_timestamp(e.timestamp),
                e.source,
                preview(&e.text, 60)
            ))
        })
        .collect::<Vec<_>>();
    f.render_widget(
        List::new(items).block(Block::default().borders(Borders::ALL).title(" History ")),
        inner[0],
    );
    let detail = app
        .history
        .get(app.history_sel)
        .map(|e| {
            format!(
                "{}\nmodel: {}{}\n\n{}",
                format_timestamp(e.timestamp),
                e.model,
                e.language
                    .as_deref()
                    .map(|l| format!("  lang: {l}"))
                    .unwrap_or_default(),
                e.text
            )
        })
        .unwrap_or_default();
    f.render_widget(
        Paragraph::new(detail)
            .wrap(Wrap { trim: false })
            .block(Block::default().borders(Borders::ALL).title(" Entry ")),
        inner[1],
    );
}

fn draw_dictionary(f: &mut Frame, app: &App, area: Rect) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
        .split(area);
    if app.dictionary.is_empty() {
        f.render_widget(
            Paragraph::new("Dictionary is empty. Press 'a' to add a word or phrase.")
                .block(Block::default().borders(Borders::ALL).title(" Dictionary ")),
            cols[0],
        );
    } else {
        let items = app
            .dictionary
            .iter()
            .enumerate()
            .map(|(i, w)| {
                ListItem::new(format!(
                    "{} {}",
                    if i == app.dictionary_sel { "❯" } else { " " },
                    w
                ))
            })
            .collect::<Vec<_>>();
        f.render_widget(
            List::new(items).block(Block::default().borders(Borders::ALL).title(" Dictionary ")),
            cols[0],
        );
    }
    f.render_widget(
        Paragraph::new(format!("{} entries", app.dictionary.len()))
            .block(Block::default().borders(Borders::ALL).title(" Count ")),
        cols[1],
    );
}

fn draw_models(f: &mut Frame, app: &App, area: Rect) {
    let items = app
        .models
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let marker = if i == app.models_sel { "❯" } else { " " };
            let active = if *m == app.prefs.model {
                " (active)"
            } else {
                ""
            };
            ListItem::new(format!(
                "{} {:<22}  {}{}",
                marker,
                m,
                if dictate::model_installed(m) {
                    "installed"
                } else {
                    "not installed"
                },
                active
            ))
        })
        .collect::<Vec<_>>();
    f.render_widget(
        List::new(items).block(
            Block::default()
                .borders(Borders::ALL)
                .title(" Models — Enter selects & downloads"),
        ),
        area,
    );
}

fn draw_settings(f: &mut Frame, app: &App, area: Rect) {
    let device_label = if app.device_index == usize::MAX {
        "system default".to_owned()
    } else {
        app.devices[app.device_index].label.clone()
    };
    let translate = if app.prefs.translate { "on" } else { "off" };
    let rows = [
        ("Model", app.selected_model().to_owned()),
        ("Translate to English", translate.to_owned()),
        ("Input device", device_label),
        ("Language", app.prefs.language.clone()),
    ];
    let items = rows
        .iter()
        .enumerate()
        .map(|(i, (k, v))| {
            ListItem::new(format!(
                "{} {:<22} {}",
                if i == app.settings_sel { "❯" } else { " " },
                k,
                v
            ))
        })
        .collect::<Vec<_>>();
    f.render_widget(
        List::new(items).block(Block::default().borders(Borders::ALL).title(" Settings ")),
        area,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elapsed_formats_minutes_and_seconds() {
        let start = Instant::now() - Duration::from_secs(65);
        assert_eq!(format_elapsed(start), "01:05");
    }

    #[test]
    fn preview_collapses_whitespace_and_truncates() {
        assert_eq!(preview("hello   world\nagain", 80), "hello world again");
        let long = "word ".repeat(40);
        let out = preview(&long, 20);
        assert!(out.ends_with('…'));
        assert!(out.chars().count() <= 20);
    }

    #[test]
    fn timestamp_formats_as_local_datetime() {
        // 2024-01-02 03:04:05 UTC — local rendering depends on TZ, so just
        // assert the shape.
        let out = format_timestamp(1_704_164_645);
        assert_eq!(out.len(), 19);
        assert_eq!(&out[4..5], "-");
        assert_eq!(&out[10..11], " ");
    }

    #[test]
    fn view_switching_wraps_around() {
        let mut app = App::new();
        app.view = View::Settings;
        app.switch_view(1);
        assert_eq!(app.view, View::Dictate);
        app.switch_view(-1);
        assert_eq!(app.view, View::Settings);
    }

    #[test]
    fn dictation_keys_do_not_fire_while_a_worker_runs() {
        let mut app = App::new();
        app.task = Some(mpsc::channel().1);
        assert!(app.busy());
        handle_view_key(
            &mut app,
            KeyEvent::new(KeyCode::Char(' '), crossterm::event::KeyModifiers::NONE),
        );
        assert!(app.recorder.is_none());
    }
}
