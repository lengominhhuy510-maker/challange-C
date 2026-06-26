# test-run.ps1 — Smoke test build local (Qwen3-4B-Instruct-2507).
# CHẠY TỪNG STEP — KHÔNG tự động execute toàn bộ. User copy/paste hoặc chạy thẳng.
#
# Yêu cầu:
#   - Docker Desktop + NVIDIA Container Toolkit (--gpus all)
#   - D:\test-c   chứa CSV test (BGK format)
#   - D:\out-c    rỗng, sẽ chứa pred.csv
#
# Image test: hothotc:test (KHÔNG động đến hothotc:latest bản nộp BGK)

$ErrorActionPreference = "Stop"

Write-Host "==== STEP 1: Build image hothotc:test ===="
Write-Host "Build từ Dockerfile.test (Qwen3-4B-Instruct-2507 bake ~8GB)"
Write-Host "Lần đầu mất ~20-40 phút tuỳ băng thông (tải Qwen3-4B + BGE-M3 + Qwen3-Reranker-4B)."
Write-Host ""
Write-Host "Command:"
Write-Host "  docker build -f Dockerfile.test -t hothotc:test ."
Write-Host ""

docker build -f Dockerfile.test -t hothotc:test .
if ($LASTEXITCODE -ne 0) { Write-Error "Build FAILED"; exit 1 }

Write-Host ""
Write-Host "==== STEP 2: Verify image ===="
docker images hothotc:test

Write-Host ""
Write-Host "==== STEP 3: Cleanup container cũ nếu có ===="
docker rm -f solver-test-4b 2>$null | Out-Null

Write-Host ""
Write-Host "==== STEP 4: Run smoke test ===="
Write-Host "Mount: D:\test-c → /data,  D:\out-c → /output"
Write-Host "Override: SOLVER_*_MODEL giữ alias 'qwen3.5:9b' (khớp served-model-name)"
Write-Host ""

docker run --rm `
    --gpus all `
    --name solver-test-4b `
    -v "D:\test-c:/data" `
    -v "D:\out-c:/output" `
    -e SOLVER_1_MODEL=qwen3.5:9b `
    -e SOLVER_2_MODEL=qwen3.5:9b `
    -e SOLVER_1_TEMPERATURE=0.2 `
    -e SOLVER_2_TEMPERATURE=0.7 `
    -e NUM_WORKERS=2 `
    hothotc:test

if ($LASTEXITCODE -ne 0) { Write-Error "Run FAILED"; exit 1 }

Write-Host ""
Write-Host "==== DONE ===="
Write-Host "Output: D:\out-c\pred.csv"
Write-Host ""
Write-Host "Cleanup khi xong test:"
Write-Host "  docker rmi hothotc:test"
