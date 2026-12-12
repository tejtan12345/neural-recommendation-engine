# Deployment and reproduction

The GitHub Pages site is a static benchmark dashboard, not a remote inference service. Real inference requires locally reproduced assets (see the detailed V5 commands in the [README](../README.md)).

Place the locally exported ONNX model and catalog into:
```
artifacts/sasrec.onnx
artifacts/catalog.npz
```
Then:
```sh
docker compose up --build
curl http://localhost:8018/health
curl -H 'Content-Type: application/json' -d '{"history":[1],"k":5}' http://localhost:8018/recommend
```
Swagger UI: http://localhost:8018/docs. The container runs unprivileged and uses a read-only artifact mount. Public exposure is not recommended without TLS, authentication, rate limiting, monitoring and appropriate data rights. The published CI uses a synthetic artifact to smoke-test the container, not to establish model quality. The local measured real-model load experiment is separate.
