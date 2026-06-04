PYTHON ?= ~/.venvs/ade/bin/python
ENGINE_SRC := $(CURDIR)/engine/src
EXISTING_PYTHONPATH := $(PYTHONPATH)
export PYTHONPATH := $(ENGINE_SRC)$(if $(EXISTING_PYTHONPATH),:$(EXISTING_PYTHONPATH))
.PHONY: help test demo-data demo-agent dashboard

help:
	@echo "Targets disponibles:"
	@echo "  make test        - ejecuta tests Python"
	@echo "  make demo-data   - genera datos sinteticos"
	@echo "  make demo-agent  - corre runner y redaccion OpenCode (ADE_SKIP_LLM=1 omite LLM)"
	@echo "  make dashboard   - arranca Streamlit sobre artefactos"

test:
	@if [ -d engine ]; then \
		$(PYTHON) -m pytest engine/tests; \
	else \
		echo "engine/ aun no existe. Completa el Hito 0 antes de ejecutar tests Python."; \
	fi

demo-data:
	@if [ -f engine/src/ade/data/generator.py ]; then \
		cd engine && $(PYTHON) -m ade.data.generator --output ../data/synthetic; \
	else \
		echo "Generador no implementado aun. Ver docs/ROADMAP.md Hito 1."; \
		exit 1; \
	fi

demo-agent:
	@if [ -f agent/opencode_plan.py ]; then \
		SKIP_FLAG=""; \
		if [ -n "$${ADE_SKIP_LLM:-}" ]; then SKIP_FLAG="--skip-llm"; fi; \
		$(PYTHON) agent/opencode_plan.py --sku "$${ADE_SKU:-SKU-SAL-MOON}" --horizon 13 --run-id "$${ADE_RUN_ID:-demo-local}" --provider "$${ADE_PROVIDER:-opencode}" --model "$${ADE_OPENCODE_MODEL:-opencode-go/deepseek-v4-flash}" $$SKIP_FLAG; \
	else \
		echo "Agente OpenCode no implementado; ejecutando runner Python headless."; \
		cd engine && $(PYTHON) -m ade.report.runner --sku "$${ADE_SKU:-SKU-SAL-MOON}" --horizon 13 --run-id "$${ADE_RUN_ID:-demo-local}"; \
	fi

dashboard:
	@if [ -f dashboard/app.py ]; then \
		$(PYTHON) -c "import streamlit" >/dev/null 2>&1 || { \
			echo "Streamlit no esta instalado en $(PYTHON). Instala la dependencia opcional con: cd engine && $(PYTHON) -m pip install -e '.[dashboard]'"; \
			exit 1; \
		}; \
		$(PYTHON) -m streamlit run dashboard/app.py; \
	else \
		echo "Dashboard no implementado aun. Ver docs/ROADMAP.md Hito 6."; \
		exit 1; \
	fi
