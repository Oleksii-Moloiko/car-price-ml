train:
	python -m ml.train

run:
	python -m uvicorn app.main:app --reload

test:
	python -m pytest -v

docker-build:
	docker build -t car-price-api .

docker-run:
	docker run -p 8000:8000 car-price-api