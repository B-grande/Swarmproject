# Swarmproject

## Docker

```sh
git clone https://github.com/B-grande/Swarmproject.git
cd Swarmproject
docker compose run --build --rm simulator
docker compose run --rm -e MPLBACKEND=Agg simulator python -m unittest discover -v
mkdir -p build
docker compose run --rm -v ./build:/swarm/build simulator make plot recovery
ls build/*.png build/*.csv
```

## Local alternative (macOS/Linux with uv, Make, ARGoS3, Buzz, and the Khepera IV plugin)

```sh
git clone https://github.com/B-grande/Swarmproject.git
cd Swarmproject
uv venv --python 3.13 .venv
. .venv/bin/activate
uv pip install -r requirements.txt
uvx ruff@0.17.5 check --no-cache .
MPLBACKEND=Agg python -m unittest discover -v
make plot recovery
ls build/*.png build/*.csv
make run
```
