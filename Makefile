UV_PY = uv run --env-file .env python

MYPY_FLAGS = --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

help:
	@echo "Available commands:"
	@echo "  make install      Install project dependencies"
	@echo "  make run          Run the application"
	@echo "  make run-offline  Run using the Hugging Face cache only"
	@echo "  make debug        Run the application in debug mode"
	@echo "  make test         Run the test suite"
	@echo "  make pre-commit   Run all pre-commit hooks"
	@echo "  make index        Index the source"
	@echo "  make clean        Remove generated caches"
	@echo "  make fclean       Remove generated caches and the virtual environment"
	@echo "  make lint         Run standard linting and type checks"
	@echo "  make lint-strict  Run strict linting and type checks"
	@echo "  make all          Install dependencies and run the application"
	@echo "  make re           Rebuild the environment and run the application"

ifeq ($(OS),Windows_NT)
define print_blue
	@powershell -NoProfile -Command "Write-Host '$(1)' -ForegroundColor Blue"
endef
define print_yellow
	@powershell -NoProfile -Command "Write-Host '$(1)' -ForegroundColor Yellow"
endef
define print_green
	@powershell -NoProfile -Command "Write-Host '$(1)' -ForegroundColor Green"
endef
else
define print_blue
	@printf '\033[0;34m%s\033[0m\n' "$(1)"
endef
define print_yellow
	@printf '\033[0;33m%s\033[0m\n' "$(1)"
endef
define print_green
	@printf '\033[0;32m%s\033[0m\n' "$(1)"
endef
endif

install:
	$(call print_blue,Installing dependencies)
	uv sync

run:
	$(call print_blue,Running the application)
	$(UV_PY) -m src

run-offline:
	$(call print_blue,Running with the Hugging Face cache only)
ifeq ($(OS),Windows_NT)
	set HF_HUB_OFFLINE=1&& $(UV_PY) -m src
else
	HF_HUB_OFFLINE=1 $(UV_PY) -m src
endif

debug:
	$(call print_blue,Running the application in debug mode)
	$(UV_PY) -m pdb -m src
	$(call print_green,Debug session complete)

test:
	$(call print_blue,Running tests)
	uv run pytest
	$(call print_green,Tests complete)

pre-commit:
	$(call print_blue,Running pre-commit hooks)
	uv run pre-commit run --all-files
	$(call print_green,Pre-commit hooks complete)

index:
	$(call print_blue,Indexing the source)
	$(UV_PY) -m src index --max-chunk-size 200 --incremental
	$(call print_green,Indexing complete)

clean:
	$(call print_yellow,Cleaning up)
ifeq ($(OS),Windows_NT)
	powershell -NoProfile -Command "Get-ChildItem -Path . -Directory -Recurse -Force | Where-Object { $$_.Name -in @('__pycache__', '.mypy_cache') } | Remove-Item -Recurse -Force; Remove-Item -Recurse -Force -ErrorAction SilentlyContinue .pytest_cache"
else
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	rm -rf __pycache__ .mypy_cache .pytest_cache
endif

fclean: clean
ifeq ($(OS),Windows_NT)
	powershell -NoProfile -Command "Remove-Item -Recurse -Force -ErrorAction SilentlyContinue .venv"
else
	rm -rf .venv
endif

lint:
	$(call print_blue,Linting the code)
	$(UV_PY) -m flake8 src tests
	$(UV_PY) -m pydocstyle --convention=pep257 src tests
	$(UV_PY) -m mypy src tests $(MYPY_FLAGS)
	$(call print_green,Linting complete)

lint-strict:
	$(call print_blue,Linting the code in strict mode)
	$(UV_PY) -m flake8 src tests
	$(UV_PY) -m pydocstyle --convention=pep257 src tests
	$(UV_PY) -m mypy src tests --strict --disable-error-code=import-untyped
	$(call print_green,Linting complete)

all: install run	

re: fclean all
	$(call print_blue,Rebuild complete)

.PHONY: all clean fclean re install run run-offline debug test lint lint-strict pre-commit help index