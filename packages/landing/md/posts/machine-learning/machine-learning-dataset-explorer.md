---
title: 'Exploring the Training Data'
description:
  'A runnable companion to Curating Language Data: embedded samples of Tatoeba,
  WiLI-2018, and the word lists explored with plain Rust in a Mars notebook.'
author: 'OpenVoice Team'
date: '2026-11-30'
order: 7
tags: ['machine-learning', 'rust', 'notebook', 'datasets', 'nlp']
---

# Exploring OpenVoice's training data

OpenVoice's language detector is only as good as the corpus behind it. The
training pipeline in `crates/voice-data` and `crates/voice-train` ingests three
sources:

- **Tatoeba** — ~13.6M short sentence translations (`id, language, text`).
- **WiLI-2018** — ~235k longer Wikipedia-style paragraphs.
- **WiLI-2018 word lists** — ~3M `(text, language, count)` frequent-word rows.

After cleaning, deduplication, label aliasing, and per-source subsampling the
final training set is **2,476,508 rows across 329 languages**.

This notebook embeds a small deterministic sample of each source — 190 Tatoeba
sentences across 19 languages, 38 WiLI paragraphs, and the top words for six
languages — and explores it with plain Rust. The same `split('\t')` parsing
works on the full CSVs.

```rust
const TATOEBA: &str = concat!(
    "eng\tLet's try something.\n",
    "eng\tI have to go to sleep.\n",
    "eng\tToday is June 18th and it is Muiriel's birthday!\n",
    "eng\tMuiriel is 20 now.\n",
    "eng\tThe password is \"Muiriel\".\n",
    "eng\tI will be back soon.\n",
    "eng\tI'm at a loss for words.\n",
    "eng\tThis is never going to end.\n",
    "eng\tI just don't know what to say.\n",
    "eng\tThat was an evil bunny.\n",
    "rus\tОдин раз в жизни я делаю хорошее дело... И оно бесполезно.\n",
    "rus\tДавайте что-нибудь попробуем!\n",
    "rus\tМне пора идти спать.\n",
    "rus\tЧто ты делаешь?\n",
    "rus\tСегодня 18 июня, и это день рождения Мюриэл!\n",
    "rus\tС днём рождения, Мюриэл!\n",
    "rus\tМюриэл сейчас 20.\n",
    "rus\tПароль «Muiriel».\n",
    "rus\tУ меня нет слов.\n",
    "rus\tНе знаю, что и сказать.\n",
    "deu\tLass uns etwas versuchen!\n",
    "deu\tIch muss schlafen gehen.\n",
    "deu\tHeute ist der 18. Juni und das ist der Geburtstag von Muiriel!\n",
    "deu\tHerzlichen Glückwunsch zum Geburtstag, Muiriel!\n",
    "deu\tMuiriel ist jetzt 20.\n",
    "deu\tDas Passwort ist \"Muiriel\".\n",
    "deu\tIch werde bald zurück sein.\n",
    "deu\tIch finde keine Worte.\n",
    "deu\tDas wird nie enden.\n",
    "deu\tIch weiß einfach nicht, was ich sagen soll.\n",
    "fra\tLorsqu'il a demandé qui avait cassé la fenêtre, tous les garçons ont pris un air innocent.\n",
    "fra\tJe ne supporte pas ce type.\n",
    "fra\tPour une fois dans ma vie je fais un bon geste... Et ça ne sert à rien.\n",
    "fra\tNe tenez aucun compte de ce qu'il dit.\n",
    "fra\tEssayons quelque chose !\n",
    "fra\tQu'est-ce que tu fais ?\n",
    "fra\tQu'est-ce que c'est ?\n",
    "fra\tAujourd'hui nous sommes le 18 juin et c'est l'anniversaire de Muiriel !\n",
    "fra\tJoyeux anniversaire Muiriel !\n",
    "fra\tMuiriel a 20 ans maintenant.\n",
    "spa\t¡Intentemos algo!\n",
    "spa\tTengo que irme a dormir.\n",
    "spa\t¿Qué estás haciendo?\n",
    "spa\t¡Hoy es 18 de junio y es el cumpleaños de Muiriel!\n",
    "spa\t¡Feliz cumpleaños, Muiriel!\n",
    "spa\tAhora, Muiriel tiene 20 años.\n",
    "spa\tLa contraseña es \"Muiriel\".\n",
    "spa\tVolveré pronto.\n",
    "spa\tNo tengo palabras.\n",
    "spa\tEsto no acabará nunca.\n",
    "por\tUma menina chorando abriu a porta.\n",
    "por\tVamos tentar alguma coisa!\n",
    "por\tPreciso ir dormir.\n",
    "por\tO sinal '&' significa 'e'.\n",
    "por\tA marca '&' significa 'e'.\n",
    "por\tUfa! Esta ladeira está difícil. Mas a volta será moleza.\n",
    "por\tNa realidade, o custo de vida está subindo cada semana.\n",
    "por\tHá um pouco de verdade no que ele está dizendo.\n",
    "por\tVai ao médico pegar a receita!\n",
    "por\tBob a lembra: \"6 pence por segundo\".\n",
    "ita\tDevo andare a dormire.\n",
    "ita\tLa parola d'accesso è \"Muiriel\".\n",
    "ita\tNon cambierà niente.\n",
    "ita\tCosterà trenta euro.\n",
    "ita\tNon ti preoccupare.\n",
    "ita\tPer farlo, bisogna correre dei rischi.\n",
    "ita\tPerché lo chiedi?\n",
    "ita\tNon sono un artista. Non ho mai avuto lo spirito per queste cose.\n",
    "ita\tL'innocenza è una cosa bella.\n",
    "ita\tNon è importante.\n",
    "jpn\tきみにちょっとしたものをもってきたよ。\n",
    "jpn\t今日は６月１８日で、ムーリエルの誕生日です！\n",
    "jpn\tお誕生日おめでとうムーリエル！\n",
    "jpn\tムーリエルは２０歳になりました。\n",
    "jpn\tパスワードは「Muiriel」です。\n",
    "jpn\t何と言ったら良いか分かりません。\n",
    "jpn\t先程、どういうわけかマイクが入りませんでした。\n",
    "jpn\tこの世界の教育にはがっかりしてしまう。\n",
    "jpn\t私は一日に100ユーロ稼ぎます。\n",
    "jpn\tすぐに諦めて昼寝をするかも知れない。\n",
    "ara\tمتى أنشئت هذه الجامعة؟\n",
    "ara\tيعزف على البيانو بشكل جيد جداً\n",
    "ara\tأتمنى لك نومًا هادئًا يا تِمِي.‏‏\n",
    "ara\tلو سمحت، أضعت طريقي.‏‏\n",
    "ara\tعيد ميلاد سعيد!‏‏\n",
    "ara\tذهبت اليوم إلى الطبيب\n",
    "ara\tإنه وسيم و ذكي.\n",
    "ara\tهذه القلعة جميلة.\n",
    "ara\tإيطاليا بلد جميل جدا.\n",
    "ara\tطقس اليوم جميل.\n",
    "heb\tמה אתה רוצה לעשות?\n",
    "heb\tחייך עכשיו, תבכה אחר-כך!\n",
    "heb\tאני עייף עכשיו.\n",
    "heb\tבבקשה תחשוב על זה.\n",
    "heb\tאתה חושב יותר מדי.\n",
    "heb\tלך לרופא לקחת מרשם!\n",
    "heb\t\"איפה הבית שלך?\" \"הוא שם\".\n",
    "heb\t\"אתה המורה של ישראל\", אמר ישו.\n",
    "heb\tמתי אתה מתעורר? אני מתעורר בשמונה.\n",
    "heb\tאני שוכב על הדשא.\n",
    "hin\tमैं मोहन के साथ गेंद खेलने जा रहा हूँ।\n",
    "hin\tक्या तुम इसे राज़ रख सकते हो?\n",
    "hin\tएवरेस्ट पर्वत दुनिया का सबसे ऊँचा पर्वत शिखर है।\n",
    "hin\tआप कहाँ बैठना चाहेंगे?\n",
    "hin\tअगर तुम्हारे पास काल यंत्र होता...\n",
    "hin\tतुम कब लौट कर आओगे?\n",
    "hin\tवह अपने दोस्त के साथ बेंच पर बैठा है।\n",
    "hin\tवह हर सुबह सैर करने जाता है।\n",
    "hin\tउसके पास बहुत सारी इतिहास की किताबें हैं।\n",
    "hin\tमेरे पास एक कुत्ता है।\n",
    "fin\tHänen äänensä kävi hermoilleni.\n",
    "fin\tLue mittarin lukema.\n",
    "fin\tSillä maalla on yhteinen raja kahden muun maan kanssa.\n",
    "fin\tImuroin pölyt lattialta pölynimurilla.\n",
    "fin\tKuulin sen suoraan naapuriltani.\n",
    "fin\tIsoisä alkoi käydä vanhaksi, joten hän jäi eläkkeelle.\n",
    "fin\tTytön kasvot kalpenivat hänen kuullessaan pojan sanat.\n",
    "fin\tHeinäkuun kymmenentenä avaamme Sapporoon sivuliikkeen.\n",
    "fin\tElämänkerran kirjoittamisessa on vaikeaa se, että se on puoliksi dokumentointia ja puoliksi taidetta.\n",
    "fin\tPerjantai-iltana kolme miestä saapui herra Whiten hotellille ja pyysi yösijaa.\n",
    "pol\tPiękne są chmury płynące po niebie.\n",
    "pol\tTwój zegarek jest na biurku.\n",
    "pol\tSpójrz na dom z czerwonym dachem.\n",
    "pol\tPogoda pogarszała się z upływem dnia.\n",
    "pol\tJak dobrze pójdzie, robię 2-3 sztuki dziennie.\n",
    "pol\tPo drodze do domu wpadnę na pocztę.\n",
    "pol\tMam w pokoju niezły burdel.\n",
    "pol\tZłapali nieprzyjaciela w zasadzkę.\n",
    "pol\tJestem w ciąży.\n",
    "pol\tNasz nauczyciel zawsze przychodzi punktualnie na zajęcia.\n",
    "tur\tDevenin belini kıran son saman çöpüdür.\n",
    "tur\tMum kendiliğinden söndü.\n",
    "tur\tMum kendi kendine söndü.\n",
    "tur\tBabam bana yatakta kitap okumamamı söyledi.\n",
    "tur\tOn, on bir, on iki, on üç, on dört, on beş, on altı, on yedi, on sekiz, on dokuz, yirmi.\n",
    "tur\tBazıları yalnızca zaman geçsin diye kitap okurlar.\n",
    "tur\tKoyu kahverengi saçları vardı.\n",
    "tur\tBu gemi okyanus yolculuğu için uygun değil.\n",
    "tur\tHemen yolculuğa hazırlan.\n",
    "tur\tMasanın üstündeki hesap makinesi benim.\n",
    "kor\t오늘은 6월 18일, Muiriel의 생일입니다!\n",
    "kor\t생일 축하해 Muiriel!\n",
    "kor\tMuiriel은 지금 20살입니다.\n",
    "kor\t비밀번호는 \"Muiriel\" 입니다.\n",
    "kor\t이건 절대 끝나지 않을거야.\n",
    "kor\t뭐라고 말해야 할지 정말 모르겠어...\n",
    "kor\t시간 있는지 잘 모르겠어요.\n",
    "kor\t이 세상의 교육이 나를 실망시켜요.\n",
    "kor\t저는 하루에 100유로를 법니다.\n",
    "kor\t왜냐하면 당신은 혼자가 되고 싶지 않기 때문이에요.\n",
    "ukr\tЯ вже закінчу коледж, коли ви вернетеся з Америки.\n",
    "ukr\tВін наказав мені негайно вийти з кімнати.\n",
    "ukr\tЯк би ти не намагався, ти не вивчиш англійську за два-три місяці.\n",
    "ukr\tПоки я не подзвонив, він не прийшов.\n",
    "ukr\tУ всесвіті багато галактик.\n",
    "ukr\tВона приймає душ щоранку.\n",
    "ukr\tНеслухняний хлопчик заблукав й оглядався по сторонах.\n",
    "ukr\tВона повільно зникала в туманному лісі.\n",
    "ukr\tНаш літак летів понад хмарами.\n",
    "ukr\tУ Майка є декілька друзів у Флориді.\n",
    "ces\tAhoj, to je Mike.\n",
    "ces\tAhoj, jak se máš?\n",
    "ces\tDobrý den, jsem Nancy.\n",
    "ces\tAhoj? Jste stále ještě tady?\n",
    "ces\tMusím jít spát.\n",
    "ces\tDneska je 18. června a je Muiriel narozeniny!\n",
    "ces\tVšechno nejlepší k narozeninám, Muiriele!\n",
    "ces\tMuiriel je 20 nyní.\n",
    "ces\tHeslo je \"Muiriel\".\n",
    "ces\tVrátím se brzy.\n",
    "nld\tWilt u een kopje koffie?\n",
    "nld\tHoe oud bent u?\n",
    "nld\tWe houden niet van regen.\n",
    "nld\tHoe is het weer?\n",
    "nld\tIn Parijs heb ik voor een maand een kamer gehuurd.\n",
    "nld\tIk koop briefpapier, postzegels en papieren zakdoekjes.\n",
    "nld\tGoedenavond, hoe maakt u het?\n",
    "nld\tGoedemorgen, hoe maakt u het?\n",
    "nld\tMuiriel is nu 20 jaar oud.\n",
    "nld\tIk weet het niet.\n",
    "swe\tVi trodde att det var ett flygande tefat.\n",
    "swe\tDetta är huset jag bodde i när jag var barn.\n",
    "swe\tVi hade roligt på stranden igår.\n",
    "swe\tJag spelade tennis hela dagen.\n",
    "swe\tDe skymtade mannen genom folkmassan.\n",
    "swe\tHan vande sig kvickt vid det kalla vädret.\n",
    "swe\tJag blev till slut klar med arbetet.\n",
    "swe\tJag kan inte komma på någon bra ursäkt till varför jag är sen till tandläkaren.\n",
    "swe\tKan du simma lika snabbt som honom?\n",
    "swe\tHan är inte läkare.\n",
);
const WILI: &str = concat!(
    "eng\tIn 1978 Johnson was awarded an American Institute of Architects Gold Medal. In 1979 he became the first recipient of the Pritzker Architecture Prize the most prestigious international architectural award.\n",
    "eng\tBussy-Saint-Georges has built its identity on a green model environment with parks and gardens. They represent 155 hectares of integrated green spaces, 9 kilometres (6 miles) of soft connecting links, 10 squares and parks in the city centre, 8 pools and more than 8,200 trees today.\n",
    "rus\tЗанимает пятое место в диптихе автокефальных поместных церквей мира. Крупнейшая религиозная организация в России, на Украине (на 2011 год по числу приходов, духовенства и культовых сооружений, но, по некоторым опросам на начало 2015 года, не по количеству верующих), в Белоруссии, Молдавии (включая Приднестровье).\n",
    "rus\tМного сделал для понимания деятельности М. В. Ломоносова и должной оценки её президент Академии наук Украины В. И. Вернадский, чьё имя в ряду русских естествоиспытателей по праву соседствует с именем первого русского учёного («Ломоносов XX века»), В. И. Вернадский возглавлял комиссию по изучению наследия в канун 150-летнего юбилея его первой лаборатории.\n",
    "deu\tIm Verlauf der Auseinandersetzungen mit den Ständen war Dietrich versucht, auf das Amt zu verzichten und es wurde geplant, einen Koadjutor zu bestimmen. Insgeheim wurde dafür einer der Söhne Caspars Friedrich von Fürstenberg und später Johann Gottfried von Fürstenberg ausersehen. Dieser Versuch, auch nach Dietrich einen Fürstenberger auf den Bischofssessel in Paderborn zu bringen, scheiterte am zunehmenden Einfluss der Wittelsbacher im Nordwesten des Heiligen Römischen Reiches. Daher wurde 1612 Ferdinand von Bayern zum Koadjutor gewählt.\n",
    "deu\tNeben Einzelhandelsgeschäften und kleineren Supermärkten direkt im Ortskern gibt es auch große Bau- und Supermärkte an der Peripherie. Mit dem Bus gelangt man schnell in die Mainzer oder Wiesbadener Innenstadt, mit dem Auto sind es wenige Minuten auf der Autobahn Richtung Frankfurt, Koblenz oder Kaiserslautern. Familien mit Kindern finden in Mombach mehrere Kindergärten, zwei Grundschulen und eine Realschule plus; andere weiterführende Schulen sind mit den öffentlichen Verkehrsmitteln in kurzer Zeit zu erreichen.\n",
    "fra\tDès les années 1920, les communes voisines d'Arnouville, Goussainville et dans une moindre mesure Louvres, desservies par la ligne ferroviaire Paris-Lille connurent une expansion démographique spectaculaire avec la création de nombreux lotissements de banlieue. Roissy, demeurée à l'écart du chemin de fer et de l'industrialisation restait un village agricole et s'appauvrit progressivement. Le nombre de commerces passa de quatre-vingt-quatre en 1896 à seulement dix-huit en 1964. Le même phénomène se produisit dans de nombreux autres villages du Pays de France non desservis par une voie ferrée.\n",
    "fra\tAttirant dans ses clubs les meilleurs joueurs des deux hémisphères, monnayant des droits de diffusion TV avantageux, populaire auprès du public qui garnit les stades, le Top 14 est aujourd'hui considéré comme le championnat national de rugby le plus riche au monde.\n",
    "spa\tEn Navidad de 1974, poco después de que interpretó la canción en francés película Papillon (Toi qui Regarde la Mer). Ella cantará la espléndida versión de Gloria Aleluya para una misa de medianoche celebrada por RTL.\n",
    "spa\tSegún el censo de 2010,[4]​ había 1462 personas residiendo en el municipio de Homer. La densidad de población era de 23,04 hab./km². De los 1462 habitantes, el municipio de Homer estaba compuesto por el 98,7 % blancos, el 0,62 % eran afroamericanos, el 0,27 % eran de otras razas y el 0,41 % eran de una mezcla de razas. Del total de la población el 0,55 % eran hispanos o latinos de cualquier raza.[5]​\n",
    "jpn\tエノが行きがかりでバスに乗ってしまい、気分が悪くなった際に助けるが、今すぐバスを降りたいと運転手に頼む際、本当のことを言ってしまうと彼女が恥ずかしい思いをすると察して「僕ウンコしたいんです!!」と言ってバスを降りた。エノは内心「私もしたいみたいじゃないの」と思うも、別れ際にエノの髪を「ふわふわのお菓子みたい」と言い、この台詞に憧れていたエノに強い衝撃を与えた。この話を聞いたリコは、以後彼のことを『ウンコ王子』または『ウンコ』というあだ名で呼ぶようになったが、エノは普通に「戸田くん」と呼んでいる。\n",
    "jpn\tシャーリー・フィールドは、サン・ベルナルド・アベニュー沿い市民センターとR&Tマーティン高校に隣接してある。1937年にマーティン高校と共に建設された。ラレド独立学区のアウトドア・アスレチックがあり、毎年ボーダー・オリンピックが開催される。通常5,000席だが、エンドゾーンに追加席を加えることで10,000席まで拡大できる。メキシコのプロ・サッカークラブがここで様々な練習試合を行い、天然芝が「良い」サッカー試合を作るとしている。フットボール、サッカーおよび陸上競技が行われる。この歴史ある競技場に大きな改修工事が計画されている。\n",
    "ara\tوعندما وصل جنود الحملة الفرنسية غرب مدينة الإسكندرية في 2 يوليو عام 1798 زحفوا على المدينة واحتلوها بعد مقاومة من جانب أهلها وحاكمها محمد كريم دامت ساعات. وبعد ذلك أخذ نابليون يزحف على القاهرة بطريق دمنهور، حيث استطاع الفرنسيون احتلال مدينة رشيد في 6 يوليو ووصلوا إلى الرحمانية وهي قرية على النيل وفي تلك الأثناء، كان المماليك يعدون جيشاً لمقاومة الجيوش الفرنسية بقيادة مراد بك حيث التقى الجيشان بالقرب من شبراخيت في 13 يوليو إلا أن الجيوش المملوكية هُزِمَت واضطرت إلى التقهقر فرجع مراد بك إلى القاهرة.\n",
    "ara\tليلة 15 مايو : دخل مسلحون داعش مدينة الرمادي، عاصمة محافظة الأنبار ، وذلك باستخدام ست سيارات ملغومة شبه متزامنة.كما أصدر داعش رسالة صوتية مسجلة لأبو بكر البغدادي يدعو جميع المسلمين للقتال ضد الحكومة العراقية في صلاح الدين والأنبار ،مدعيا أن هذا واجبهم كمسلمين. ودعا البغدادي في التسجيل المسلمين للهجرة إلي \"أرض الخلافة\" وهي الأراضي التي يسيطر عليها التنظيم في سوريا والعراق وقال أيضاً أن هذه الحرب ليست حرب تنظيم الدولة الإسلامية بل حرب جميع المسلمين التي يتولي قيادتها التنظيم مشيرا إلي أنها \"حرب المسلمين ضد الكفار \"، بهذه الرسالة أنتهت الشائعات حول وفاته.\n",
    "hin\tमहाराष्ट्र, १ मई १९६० को भारत का राज्य बनाया गया था। इस दिन को हम महाराष्ट्र दिन के भी नाम से जानते है। शुरू में महाराष्ट्र में २६ जिले थे। उसके बाद १० नये जिले बनाएँ गये है। वर्तमान के महाराष्ट्र में ३६ जिले है। इन जिलों को छह प्रशासनिक विभागों में विभाजित किया गया है।\n",
    "hin\tमुन्दुम नेरियथुम साडी जो केवल एक पारंपरिक पोशाक केरल, दक्षिण भारत में महिलाओं के शरीर के निचले हिस्से को कवर के प्राचीन रूप की सबसे पुराना अवशेष है। मुन्दु मूल पारंपरिक टुकड़ा है या कम परिधान साडी का प्राचीन रूप है जो मलयालम में 'के रूप में थुनि' (अर्थ कपड़े), नेरियथुम रूपों जबकि ऊपरी परिधान मुन्दु चिह्नित।\n",
    "fin\tEino Leinon tyyli muuttui hänen 35 vuotta kestäneen kirjallisen uransa kuluessa. Varhaiseen tuotantoonsa, kuten Helkavirsiin, hän on saanut vaikutteita Kalevalasta. Hän palasi kansallisromanttisiin teemoihin uudestaan viimeisinä vuosinaan.\n",
    "fin\tKuudes sukupolvi (noin 1999–2006), \"128-bittinen sukupolvi\", laajensi pelikonsolien käyttömahdollisuuksia esimerkiksi elokuvien katseluun ja Internet-käyttöön. Laitteissa on yleensä mahdollisuus ethernet-verkon, näppäimistön ja hiiren käyttöön. Kuudennen sukupolven kohdalla tuli myös ensimmäinen kovalevyllinen konsoli, Xbox, joka sisältää 8 gigatavun kiintolevyn.\n",
    "pol\tTeksas jest największym producentem energii elektrycznej w Stanach Zjednoczonych. Na terenie stanu licznie występują złoża surowców mineralnych m.in. 30% krajowego wydobycia ropy naftowej i gazu ziemnego, 50% siarki, ponadto wydobywa się grafit, gips, sól kamienna, baryt, rudy żelaza, magnezyty\n",
    "pol\tTiangong 2 (chiń. 天宫二号, Pałac Niebiański nr 2) – chiński moduł orbitalny przeznaczony do eksperymentów na orbicie z udziałem załogowego statku kosmicznego Shenzhou 11 oraz towarowego Tianzhou. Eksperymenty te będą stanowiły etap w pracach nad chińską stałą stacją orbitalną. Tiangong 2 umieszczony został na orbicie 15 września 2016 r. za pomocą rakiety Chang Zheng 2F. W październiku 2016 roku zacumował do niego załogowy Shenzhou 11 z dwójką załogi, a w kwietniu 2017 zadokował zaopatrzeniowy Tianzhou 1.\n",
    "tur\tArianespace şirketi Vega'yı, kutupsal ve Güneş eşzamanlı yörüngelere gidecek olan görevler için uyarlanmış bir fırlatma sistemi olarak pazarlamaktadır. Yeterlilik kanıtlama uçuşunda, VEGA ana görev-yükü olan 386,8 kg ağırlığındaki LARES uydusunu, 1450 km yükseklikteki dairesel bir yörüngeye çıkararak 69,5 derecelik bir eğimle yerleştirmiştir.\n",
    "tur\t\"Heroes\" 2015 Eurovision Şarkı Yarışması'nı 365 puanla kazandı. Bu Eurovision tarihinde en yüksek üçüncü puandır. Aynı zamanda 2009 yılından bu yana ilk defa birinciyi tele oylama değil jüri oyları belirlemiştir.\n",
    "ukr\tВін веде успішну кар'єру вокаліста: бере участь у концертах та збірниках, і випускає сольні альбоми та сингли. Крім того, він виконує теми в «Анжеліку» OVA-3, «Таємничої грі: Легенда Вічного Світла» OVA-3 і «Білому Хресті»\n",
    "ukr\tАртемов А. А Памятники градостроительства и архитектуры Украинской ССР. Иллюстрированный справочник-каталог. В 4-х т. Т.2. Винницкая, Волынская, Ворошиловградская, Днепропетровская, Донецкая, Житомирская, Закарпатская, запорожская, Ивано-Франковская, Кировоградская, Крымская области. — Киев.: Будівельник, 1984. — 336с.\n",
    "ces\tBěhem 19. století, s rozvojem průmyslu v podhůří (sklářství) a úpadkem horských řemesel (čihařství, uhlířství) budaři (jmenovitě budařové Schneider, Filip, Štěpán) postupně odcházejí do údolí a prázdné příbytky skupuje majitel panství.\n",
    "ces\tKao-šeng měl být využit k přepravě 1100, 1220, nebo 1500 čínských vojáků, členů expedičního sboru na potlačení nepokojů v Koreji. Dne 23. července 1894 vyplul z čínského přístavu u pevnosti Ta-Ku a zamířil do korejského Asanu. Doprovod mu dělal dělový člun Čchao-ťiang. Kolem 9. hodiny ranní 25. července narazil na japonský svaz složený z chráněných křižníků Akicušima a Naniwa. Kapitán Naniwy Heihačiró Tógó dal příkaz k zastavení lodě (Čchao-ťiang se mezitím vypařil, pronásledován Akicušimou).\n",
    "nld\tDeliège werd gemeenteraadslid (1938) en burgemeester (1947-1970) van Binche. Hij was ook provincieraadslid van 1946 tot 1958. Hij nam initiatieven voor de heropleving van het carnaval van Binche. Hij stichtte het Internationaal Museum van het Carnaval en de Maskers.\n",
    "nld\tI Washed My Hands in Muddy Water is een countrylied dat geschreven is door de Amerikaanse countryzanger Joe Babcock (1932). Stonewall Jackson was in 1965 de eerste die het op de plaat zette. De single bereikte de achtste plaats in de Hot Country Singles, de country-hitparade (thans de Hot Country Songs geheten). Daarna is het nummer ook door anderen opgenomen, onder wie Charlie Rich, Johnny Rivers en Elvis Presley.\n",
    "swe\tSebes, Joseph; Pereira Thomas (1961) (på eng). The Jesuits and the Sino-Russian treaty of Nerchinsk (1689): the diary of Thomas Pereira. Bibliotheca Instituti historici S. I., 99-0105377-3 ; 18. Rome. Libris 677492\n",
    "swe\tGatunätet i Lunds stadskärna är på många ställen många hundra år gammalt. Under 1900-talet gjordes dock en del förändringar. Så här står det i den andra upplagan av Nordisk familjebok, utgiven år 1912:\n",
    "ita\tL'ufficio progettazione, sembra ormai certo, si trasferirà a Noale, mentre alla fine anno partono i lavori di ristrutturazione degli stabilimenti di via Parodi 57, con progetto e concessione edilizia già appese sull'esterno della fabbrica. L'operazione ha causato la messa in cassa integrazione di buona parte degli impiegati e il sorgere di numerose polemiche\n",
    "ita\tNel 2008 consolida la propria presenza nel mercato francese con l'acquisizione del ramo tissue di Novacare s.a. con lo stabilimento di Laval quasi interamente dedicato alla produzione di articoli per il mercato AFH (away from home).\n",
    "por\tDiante destes gerenciamentos, podendo ser feitos pela própria empresa (mais comum em média e grandes empresas) ou até mesmo por empresas terceiras especializadas em monitoramento de redes (NOC), é notável o ganho de agilidade e eficiência em prol dos objetivos da empresa.\n",
    "por\tBesemer, S., Van der Geest, V., Murray, J., Bijleveld, C. C. J. H. and Farrington, D. P. (2011) The relationship between parental imprisonment and offspring offending in England and the Netherlands. British Journal of Criminology, 51, 413-437.\n",
    "heb\tבראמלי המשיך לגור בביתו עד שנת 1951. בשנה זו הודיעה מצרים באופן חד צדדי על ביטול ההסכם האנגלו-מצרי משנת 1936, נקטה בצעדים נגד אנשי הצבא הבריטי ובסיסיהם וגירשה מן הארץ את נציגיה הקולוניאליים של בריטניה. בראמלי ובני משפחתו נכללו במגורשים. בראמלי נאלץ לעזוב את מצרים לאחר 59 שנים ועבר לגור באיטליה בבית השייך למשפחתו בעיר פירנצה, שם בילה את שארית חייו עד למותו בשנת 1960.\n",
    "heb\tתרופות ווזו-קונסטריקטיות (אפינפרין, פנילאפרין, ואזופרסין, דופמין לתת לחץ דם)- תרופות אלו משמשות לשמר לחץ דם סיסטמי אצל חולים עם אי-ספיקת לב חריפה. לרוב, דופמין נמצא הכי בשימוש במצבים הדורשים שימור לחץ דם סיסטמי- הוא פועל על רצפטור בתא1 ואלפא1 ורצפטורים לדופמין בלב ובסירקולציה. במינון גבוה יחסית, האפקט של דופמין על אלפא1 גובר על הרצפטורים הדופמינרגיים שלו, והוא פועל באמצעות ווזו-קונסטריקציה כלומר כיווץ של כלי דם פריפריים.\n",
    "kor\t효모는 세포 수준의 생물학에서 모델 생물의 첫 번째 본보기로 간주해도 좋을 것이다. 호흡 및 효소에 대한 생화학 분야는 여기에서 시작된다. 이어 아카빤카비가 유전학 연구에서 이용되면서 유명해졌다. 그 이후에도 기초 생물학의 여러 분야는 미생물을 모델로 사용하여 왔으나, 오히려 균류보다 더 작고 단순한 미생물이다 박테리아류나 바이러스가 분자 생물학이나 유전학의 모델로 사용되는 것이 많아졌다. 그러나 이러한 생물은 원핵 세포이며 우리와 같은 진핵 세포가 아니므로 가장 다루기 쉬운 진핵 생물로 균류가 사용되는 예는 많다. 자주 사용되는 것은 신진 효모 Saccharomyces cerevisiae와 분열 효모 Schizosaccharomyces pombe이다.\n",
    "kor\t대한민국에서의 21세기 현대적인 좌익국민주의는 1970년대 후반에서 1980년대 후반까지 민족해방(NL)이라는 진보적인 민주화 운동을 통해서 처음으로 나타났다. 이들중 극소수는 조선민주주의인민공화국의 좌파 파시즘적인 주체사상을 신념으로 가진 세력도 있었지만, 대다수는 비주류이며, 반미적인 좌익국민주의자들이 대부분이다. 대한민국에서 좌익국민주의는 당시는 노동착취가 만연하고 기득권 그리고 주류 정치인들은 국민주의를 운운해 우민화 정책을 이용하면서, 자신들은 철저한 친미주의자인 시대였고, 이런 시대에서 평등 그리고 복지가 아닌 과한 경쟁과 기득권 안정만을 추구하는적인 사상을 지닌 정치인들이 많았던 시기라는 점에서 큰 지지를 얻었다. 그러나 이러한 운동은 마르크스 사상을 기초로 한다는 하에 반공주의가 심화된 대한민국에서는 지속적으로 지지를 얻기 힘들었다. 또한 반미적이고 국민주의적이며, 사회주의적인 생각을 가지고 있는 좌익국민주의자들은 때때로 조선민주주의인민공화국과 비슷하다는 소리와 함께 조작된 간첩사건의 주역도 되었다.\n",
);
const WORDS: &str = concat!(
    "eng\tthe\t4962\n",
    "eng\tof\t2368\n",
    "eng\tin\t2143\n",
    "eng\tand\t2097\n",
    "eng\ta\t1609\n",
    "eng\tto\t1470\n",
    "eng\twas\t875\n",
    "eng\tfor\t664\n",
    "eng\tas\t664\n",
    "eng\tis\t574\n",
    "eng\ton\t565\n",
    "eng\twith\t542\n",
    "eng\the\t527\n",
    "eng\tby\t508\n",
    "eng\tthat\t461\n",
    "deu\tder\t2524\n",
    "deu\tdie\t1848\n",
    "deu\tund\t1659\n",
    "deu\tin\t1277\n",
    "deu\tvon\t881\n",
    "deu\tim\t748\n",
    "deu\tden\t730\n",
    "deu\tdes\t651\n",
    "deu\tmit\t568\n",
    "deu\tdas\t517\n",
    "deu\ter\t488\n",
    "deu\twurde\t477\n",
    "deu\tdem\t444\n",
    "deu\tzu\t408\n",
    "deu\tauf\t408\n",
    "jpn\tの\t7460\n",
    "jpn\tに\t5292\n",
    "jpn\tた\t4281\n",
    "jpn\tる\t4111\n",
    "jpn\tと\t3730\n",
    "jpn\tは\t3712\n",
    "jpn\tを\t3334\n",
    "jpn\tし\t3332\n",
    "jpn\tて\t3281\n",
    "jpn\tで\t3234\n",
    "jpn\tが\t3068\n",
    "jpn\tい\t2992\n",
    "jpn\tれ\t2542\n",
    "jpn\tな\t2266\n",
    "jpn\t年\t1783\n",
    "ara\tفي\t2767\n",
    "ara\tمن\t1963\n",
    "ara\tعلى\t994\n",
    "ara\tإلى\t689\n",
    "ara\tأن\t514\n",
    "ara\tالتي\t385\n",
    "ara\tعن\t374\n",
    "ara\tعام\t363\n",
    "ara\tأو\t346\n",
    "ara\tما\t310\n",
    "ara\tمع\t306\n",
    "ara\tبعد\t296\n",
    "ara\tكان\t275\n",
    "ara\tو\t274\n",
    "ara\tالذي\t223\n",
    "rus\tв\t2763\n",
    "rus\tи\t1971\n",
    "rus\tна\t872\n",
    "rus\tс\t744\n",
    "rus\tпо\t433\n",
    "rus\tгода\t406\n",
    "rus\tне\t310\n",
    "rus\tк\t292\n",
    "rus\tа\t275\n",
    "rus\tиз\t256\n",
    "rus\tо\t251\n",
    "rus\tдля\t246\n",
    "rus\tчто\t245\n",
    "rus\tкак\t224\n",
    "rus\tего\t221\n",
    "fin\tja\t1883\n",
    "fin\ton\t951\n",
    "fin\toli\t499\n",
    "fin\thän\t349\n",
    "fin\tvuonna\t342\n",
    "fin\tmyös\t280\n",
    "fin\tjoka\t203\n",
    "fin\tmutta\t201\n",
    "fin\tettä\t184\n",
    "fin\tsen\t182\n",
    "fin\tei\t173\n",
    "fin\tse\t162\n",
    "fin\tsekä\t153\n",
    "fin\tovat\t138\n",
    "fin\tvuoden\t125\n",
);

// Split "a\tb\tc" rows into field vectors, dropping short lines.
fn tsv_rows(tsv: &str, min_fields: usize) -> Vec<Vec<&str>> {
    tsv.lines()
        .filter_map(|line| {
            let fields: Vec<&str> = line.split('\t').collect();
            (fields.len() >= min_fields).then_some(fields)
        })
        .collect()
}

let tatoeba = tsv_rows(TATOEBA, 2);
let wili = tsv_rows(WILI, 2);
let words = tsv_rows(WORDS, 3);

println!("tatoeba rows: {}", tatoeba.len());
println!("wili rows:    {}", wili.len());
println!("word rows:    {}", words.len());
```

```text
tatoeba rows: 190
wili rows:    38
word rows:    90
```

```rust
use std::collections::BTreeMap;

// Sentence counts per language in the Tatoeba sample.
let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
for row in &tatoeba {
    *counts.entry(row[0]).or_insert(0) += 1;
}

let mut table: Vec<(&&str, &usize)> = counts.iter().collect();
table.sort_by(|a, b| b.1.cmp(a.1));
for (lang, n) in &table {
    println!("{lang}\t{n}");
}
```

```text
tatoeba rows: 190
wili rows:    38
word rows:    90
ara	10
ces	10
deu	10
eng	10
fin	10
fra	10
heb	10
hin	10
ita	10
jpn	10
kor	10
nld	10
pol	10
por	10
rus	10
spa	10
swe	10
tur	10
ukr	10
```

```rust
// Character-length profile per language: the signal a char-CNN sees.
for (lang, n) in &table {
    let lens: Vec<usize> = tatoeba
        .iter()
        .filter(|r| r[0] == **lang)
        .map(|r| r[1].chars().count())
        .collect();
    let mean = lens.iter().sum::<usize>() as f64 / lens.len() as f64;
    let min = lens.iter().min().unwrap();
    let max = lens.iter().max().unwrap();
    println!("{lang}\tn={n}\tmean={mean:.1}\tmin={min}\tmax={max}");
}
```

```text
tatoeba rows: 190
wili rows:    38
word rows:    90
ara	10
ces	10
deu	10
eng	10
fin	10
fra	10
heb	10
hin	10
ita	10
jpn	10
kor	10
nld	10
pol	10
por	10
rus	10
spa	10
swe	10
tur	10
ukr	10
ara	n=10	mean=21.3	min=15	max=33
ces	n=10	mean=23.8	min=15	max=45
deu	n=10	mean=31.7	min=19	max=62
eng	n=10	mean=25.8	min=18	max=48
fin	n=10	mean=51.6	min=20	max=101
fra	n=10	mean=42.2	min=21	max=90
heb	n=10	mean=21.9	min=15	max=34
hin	n=10	mean=31.8	min=19	max=48
ita	n=10	mean=27.9	min=17	max=65
jpn	n=10	mean=18.2	min=15	max=23
kor	n=10	mean=19.7	min=15	max=28
nld	n=10	mean=28.6	min=15	max=55
pol	n=10	mean=34.7	min=15	max=57
por	n=10	mean=35.4	min=18	max=56
rus	n=10	mean=26.3	min=15	max=58
spa	n=10	mean=24.9	min=15	max=50
swe	n=10	mean=39.4	min=19	max=79
tur	n=10	mean=40.5	min=24	max=88
ukr	n=10	mean=40.2	min=25	max=65
```

```rust
// WiLI-2018 texts are paragraphs, not sentences — count words instead.
let word_counts: Vec<usize> = wili
    .iter()
    .map(|r| r[1].split_whitespace().count())
    .collect();
let mean_words = word_counts.iter().sum::<usize>() as f64 / word_counts.len() as f64;
let max_words = word_counts.iter().max().unwrap();
println!("wili texts: {}", wili.len());
println!("mean words/text: {mean_words:.1}");
println!("max words/text:  {max_words}");
println!();
println!("sample (est, first 160 chars):");
println!("{}", &wili[0][1].chars().take(160).collect::<String>());
```

```text
tatoeba rows: 190
wili rows:    38
word rows:    90
ara	10
ces	10
deu	10
eng	10
fin	10
fra	10
heb	10
hin	10
ita	10
jpn	10
kor	10
nld	10
pol	10
por	10
rus	10
spa	10
swe	10
tur	10
ukr	10
ara	n=10	mean=21.3	min=15	max=33
ces	n=10	mean=23.8	min=15	max=45
deu	n=10	mean=31.7	min=19	max=62
eng	n=10	mean=25.8	min=18	max=48
fin	n=10	mean=51.6	min=20	max=101
fra	n=10	mean=42.2	min=21	max=90
heb	n=10	mean=21.9	min=15	max=34
hin	n=10	mean=31.8	min=19	max=48
ita	n=10	mean=27.9	min=17	max=65
jpn	n=10	mean=18.2	min=15	max=23
kor	n=10	mean=19.7	min=15	max=28
nld	n=10	mean=28.6	min=15	max=55
pol	n=10	mean=34.7	min=15	max=57
por	n=10	mean=35.4	min=18	max=56
rus	n=10	mean=26.3	min=15	max=58
spa	n=10	mean=24.9	min=15	max=50
swe	n=10	mean=39.4	min=19	max=79
tur	n=10	mean=40.5	min=24	max=88
ukr	n=10	mean=40.2	min=25	max=65
wili texts: 38
mean words/text: 50.7
max words/text:  100

sample (est, first 160 chars):
In 1978 Johnson was awarded an American Institute of Architects Gold Medal. In 1979 he became the first recipient of the Pritzker Architecture Prize the most pr
```

```rust
// Top frequent words per language from the WiLI word lists.
let mut by_lang: BTreeMap<&str, Vec<(&str, i64)>> = BTreeMap::new();
for row in &words {
    let count: i64 = row[2].parse().unwrap_or(0);
    by_lang.entry(row[0]).or_default().push((row[1], count));
}
for (lang, mut list) in by_lang {
    list.sort_by(|a, b| b.1.cmp(&a.1));
    let top: Vec<String> = list.iter().take(5)
        .map(|(w, c)| format!("{w}({c})")).collect();
    println!("{lang}\t{}", top.join(", "));
}
```

```text
tatoeba rows: 190
wili rows:    38
word rows:    90
ara	10
ces	10
deu	10
eng	10
fin	10
fra	10
heb	10
hin	10
ita	10
jpn	10
kor	10
nld	10
pol	10
por	10
rus	10
spa	10
swe	10
tur	10
ukr	10
ara	n=10	mean=21.3	min=15	max=33
ces	n=10	mean=23.8	min=15	max=45
deu	n=10	mean=31.7	min=19	max=62
eng	n=10	mean=25.8	min=18	max=48
fin	n=10	mean=51.6	min=20	max=101
fra	n=10	mean=42.2	min=21	max=90
heb	n=10	mean=21.9	min=15	max=34
hin	n=10	mean=31.8	min=19	max=48
ita	n=10	mean=27.9	min=17	max=65
jpn	n=10	mean=18.2	min=15	max=23
kor	n=10	mean=19.7	min=15	max=28
nld	n=10	mean=28.6	min=15	max=55
pol	n=10	mean=34.7	min=15	max=57
por	n=10	mean=35.4	min=18	max=56
rus	n=10	mean=26.3	min=15	max=58
spa	n=10	mean=24.9	min=15	max=50
swe	n=10	mean=39.4	min=19	max=79
tur	n=10	mean=40.5	min=24	max=88
ukr	n=10	mean=40.2	min=25	max=65
wili texts: 38
mean words/text: 50.7
max words/text:  100

sample (est, first 160 chars):
In 1978 Johnson was awarded an American Institute of Architects Gold Medal. In 1979 he became the first recipient of the Pritzker Architecture Prize the most pr
ara	في(2767), من(1963), على(994), إلى(689), أن(514)
deu	der(2524), die(1848), und(1659), in(1277), von(881)
eng	the(4962), of(2368), in(2143), and(2097), a(1609)
fin	ja(1883), on(951), oli(499), hän(349), vuonna(342)
jpn	の(7460), に(5292), た(4281), る(4111), と(3730)
rus	в(2763), и(1971), на(872), с(744), по(433)
```

## What the sample shows

The three sources cover different regimes: Tatoeba sentences are short and
formulaic (mean ~40–90 characters), WiLI paragraphs run to hundreds of words,
and the word lists expose each language's function-word skeleton. Together they
give the char-CNN both breadth — 329 classes — and enough per-class signal to
learn character n-gram statistics.

The full pipeline applies NFC normalization, whitespace collapse, dedup against
conflicting labels, and subsampling caps (`max_examples_per_language` = 30,812
in the shipped metrics) on top of this raw material. See _Curating Language
Data_ for the cleaning stages.
