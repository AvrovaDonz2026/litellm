#!/usr/bin/env bash
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/litellm-oidc-${UID}.lock"
flock 9
workdir=$(mktemp -d)
cluster="oidc-$(openssl rand -hex 5)"
export KUBECONFIG="$workdir/kubeconfig"

cleanup() {
    local status=$?
    trap - EXIT INT TERM HUP
    kind delete cluster --name "$cluster" || status=1
    docker builder prune --force --filter until=24h || status=1
    rm -rf -- "$workdir"
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

kind create cluster --name "$cluster" --image kindest/node:v1.34.11 --wait 2m
dex=ghcr.io/dexidp/dex:v2.44.0
python=python:3.12-slim
for image in "$python" "$dex"; do
    docker image inspect "$image" --format 'Using local base image {{.Id}}' 2>/dev/null || docker pull "$image"
done
kind load docker-image --name "$cluster" "$dex" "$python"

openssl req -x509 -newkey rsa:2048 -nodes -days 1 -subj /CN=localhost \
    -addext subjectAltName=DNS:localhost -keyout "$workdir/key" -out "$workdir/cert" 2>/dev/null
openssl rand -hex 20 >"$workdir/password"
hash=$(python3 -c 'import bcrypt, sys; print(bcrypt.hashpw(sys.stdin.buffer.read().strip(), bcrypt.gensalt()).decode())' <"$workdir/password")
cat >"$workdir/dex.yaml" <<EOF
issuer: https://localhost:5556
storage: {type: memory}
web: {https: "0.0.0.0:5556", tlsCert: /dex/cert, tlsKey: /dex/key}
enablePasswordDB: true
staticPasswords:
  - email: user@example.test
    username: user
    userID: test-user
    hash: "$hash"
staticClients:
  - id: proxy
    name: proxy
    secret: $(openssl rand -hex 24)
    redirectURIs: ["https://localhost:4000/sso/callback"]
EOF
kubectl create secret generic dex --from-file="$workdir/dex.yaml" \
    --from-file="$workdir/key" --from-file="$workdir/cert" --from-file="$workdir/password"
kubectl apply -f - <<EOF
apiVersion: v1
kind: Pod
metadata: {name: oidc}
spec:
  automountServiceAccountToken: false
  volumes:
    - name: config
      secret: {secretName: dex}
  containers:
    - name: dex
      image: $dex
      args: [dex, serve, /dex/dex.yaml]
      volumeMounts: [{name: config, mountPath: /dex, readOnly: true}]
      readinessProbe:
        httpGet: {scheme: HTTPS, port: 5556, path: /.well-known/openid-configuration}
    - name: source
      image: $python
      command: [sleep, infinity]
      volumeMounts: [{name: config, mountPath: /dex, readOnly: true}]
EOF
kubectl wait --for=condition=Ready pod/oidc --timeout=120s
git ls-files -z --cached --others --exclude-standard -- litellm tests pyproject.toml uv.lock packaging ':/*.json' |
    python3 -c 'import os,sys; sys.stdout.buffer.writelines(p+b"\0" for p in sys.stdin.buffer.read().split(b"\0") if os.path.lexists(p))' |
    tar --null -T - -cf - | kubectl exec -i oidc -c source -- tar -xf - -C /tmp
kubectl exec oidc -c source -- sh -ec 'cd /tmp && python -m compileall -q litellm'
"$@"
