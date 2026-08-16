install:
	pip install -r requirements.txt

install-desktop:
	bash scripts/setup_laptop.sh

install-desktop-win:
	scripts\setup_laptop.bat

check-desktop:
	python scripts/check_laptop_env.py

run:
	python main.py --mode full

run-cli:
	python main.py --mode cli

test:
	pytest tests/ -v
