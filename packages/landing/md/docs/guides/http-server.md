# HTTP server

`linguae serve` starts a small HTTP/1.1 server that exposes the same detector as
the CLI — no extra dependencies, the model is embedded in the binary.

## Run

```bash
linguae serve                          # http://127.0.0.1:8080
linguae serve --addr 0.0.0.0:9000      # custom bind address
linguae serve --token s3cret           # require Authorization: Bearer s3cret
```

The token can also come from `LINGUAE_SERVE_TOKEN`. Artifact selection uses the
same rules as the CLI (`--artifact` / `LINGUAE_ARTIFACT_DIR`, then the embedded
model).

## Endpoints

| Method | Path          | Description                               |
| ------ | ------------- | ----------------------------------------- |
| POST   | `/api/detect` | Single text detection (`{"text": "..."}`) |
| POST   | `/detect`     | Alias of `/api/detect`                    |
| GET    | `/health`     | Liveness probe (`{"status":"ok"}`)        |
| GET    | `/status`     | Uptime seconds + request count            |
| GET    | `/info`       | Model/artifact metadata                   |
| GET    | `/openapi`    | OpenAPI 3.0 spec for the API              |

```bash
curl -X POST http://127.0.0.1:8080/api/detect \
  -H "Content-Type: application/json" \
  -d '{"text":"Bonjour tout le monde"}'
# {"text":"...","language":"fra","confidence":0.99,"top_k":[...]}
```

`GET /openapi` returns the full OpenAPI document; `top_k` alternatives per
response are configured with `linguae serve --top-k N` (default 3).
