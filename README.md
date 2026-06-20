# p05_lunar_lander

## Using uv

Install `uv` if you do not have it yet:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Create or update the local environment from `pyproject.toml` and `uv.lock`:

```sh
uv sync
```

Run Python inside the project environment:

```sh
uv run python
```

Open the notebook:

```sh
uv run --with jupyter jupyter lab lunar_lander.ipynb
```

Add a new dependency:

```sh
uv add package-name
```

After changing dependencies, commit both `pyproject.toml` and `uv.lock`.
