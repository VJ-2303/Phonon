PYTHON ?= python
DATA ?= data/dialogue
export PYTHONDONTWRITEBYTECODE := 1

.PHONY: test check smoke bench profile clean

test:
	$(PYTHON) -m unittest discover -s tests -v

check: test
	$(PYTHON) -c 'import sys; from pathlib import Path; [compile(Path(f).read_bytes(), f, "exec") for f in sys.argv[1:]]' *.py phonon/*.py tests/*.py
	bash -n env_setup_linux.sh
	bash -n smoke.sh
	$(PYTHON) train_phonon_linux.py --help >/dev/null
	$(PYTHON) prepare_dialogue.py --help >/dev/null
	$(PYTHON) build_pilot.py --help >/dev/null
	$(PYTHON) build_corpus.py --help >/dev/null

smoke:
	./smoke.sh

bench:
	$(PYTHON) bench_silicon_gate.py --seconds 300

profile:
	$(PYTHON) train_phonon_linux.py --data "$(DATA)" --out-dir runs/profile --profile-steps 12

# Only remove bytecode generated in the source tree.
clean:
	@for dir in __pycache__ phonon/__pycache__ tests/__pycache__; do \
		if [ -d "$$dir" ] && [ ! -L "$$dir" ]; then \
			find "$$dir" -maxdepth 1 -type f -name '*.pyc' -delete; \
			rmdir --ignore-fail-on-non-empty "$$dir"; \
		fi; \
	done
