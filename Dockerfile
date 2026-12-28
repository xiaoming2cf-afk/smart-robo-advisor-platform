FROM node:24-bookworm-slim AS ui
WORKDIR /build
COPY package.json package-lock.json ./
RUN npm ci --include=dev --no-audit --no-fund
COPY index.html tsconfig*.json vite.config.ts ./
COPY src ./src
ENV VITE_EDUCATION_ONLY=1
RUN npm run build

FROM python:3.12-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 LAB_SECURE_COOKIES=1
COPY backend/education/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home lab
COPY backend/__init__.py ./backend/
COPY backend/education ./backend/education
COPY --from=ui /build/dist ./dist
USER lab
EXPOSE 10000
CMD ["sh", "-c", "exec python -m uvicorn backend.education.app:app --host 0.0.0.0 --port ${PORT:-10000}"]
