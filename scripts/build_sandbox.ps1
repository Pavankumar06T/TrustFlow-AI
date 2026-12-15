# Build the Docker sandbox image used to run generated code (requires Docker Desktop running).
$root = Split-Path -Parent $PSScriptRoot
docker build -t trustml-sandbox:latest -f (Join-Path $root "docker\sandbox.Dockerfile") (Join-Path $root "docker")
