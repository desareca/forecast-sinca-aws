# Empuja sinca-train:<sha> a ECR con las llaves de sinca-local (contenedor dev).
param([Parameter(Mandatory = $true)][string]$Sha)

$ErrorActionPreference = "Stop"

function Fallar([string]$Mensaje) {
    [Console]::Error.WriteLine($Mensaje)
    exit 1
}

docker image inspect "sinca-train:$Sha" *> $null
if ($LASTEXITCODE -ne 0) {
    Fallar "no existe la imagen local sinca-train:$Sha (corre campaign.py build)"
}

$registro = docker compose run --rm -T dev python scripts/campaign.py ecr-login --registro
if ($LASTEXITCODE -ne 0) {
    Fallar "no se pudo obtener el registro de ECR"
}
$registro = $registro.Trim()
if ([string]::IsNullOrWhiteSpace($registro)) {
    Fallar "registro de ECR vacio"
}

docker compose run --rm -T dev python scripts/campaign.py ecr-login --password | docker login --username AWS --password-stdin $registro
if ($LASTEXITCODE -ne 0) {
    Fallar "fallo el login en ECR"
}

docker tag "sinca-train:$Sha" "$registro/sinca-train:$Sha"
if ($LASTEXITCODE -ne 0) {
    Fallar "fallo el docker tag"
}

docker push "$registro/sinca-train:$Sha"
if ($LASTEXITCODE -ne 0) {
    Fallar "fallo el docker push"
}
