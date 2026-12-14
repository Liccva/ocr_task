import io
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from .extract import response_for
from .paddle import create_table_recognizer

MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 20_000_000


class OCRCell(BaseModel):
    value: str | None
    raw_text: str | None
    rowspan: int
    colspan: int


class TableRow(BaseModel):
    row: str
    cells: dict[str, OCRCell]


class OCRTable(BaseModel):
    name: str
    rows: list[TableRow]


class OCRResult(BaseModel):
    document_type: str
    tables: list[OCRTable]
    text_outside_tables: str
    warnings: list[str]


@asynccontextmanager
async def lifespan(app):
    app.state.recognize = create_table_recognizer()
    app.state.lock = Lock()
    yield


app = FastAPI(title="Распознавание таблиц", lifespan=lifespan, docs_url=None, redoc_url=None)
app.mount("/docs-assets", StaticFiles(directory=Path("/opt/swagger"), check_dir=False), name="docs-assets")


@app.get("/docs", include_in_schema=False)
def docs():
    return get_swagger_ui_html(
        openapi_url="/openapi.json", title=app.title,
        swagger_js_url="/docs-assets/swagger-ui-bundle.js",
        swagger_css_url="/docs-assets/swagger-ui.css",
        swagger_favicon_url="/docs-assets/favicon-32x32.png",
        swagger_ui_parameters={"validatorUrl": None},
    )


def decode_upload(data):
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Размер файла должен быть до 20 МБ.")
    try:
        with Image.open(io.BytesIO(data)) as original:
            if original.format not in {"JPEG", "PNG"}:
                raise HTTPException(415, "Загрузите страницу в JPG или PNG.")
            if original.width * original.height > MAX_PIXELS:
                raise HTTPException(413, "Разрешение должно быть до 20 мегапикселей.")
            if getattr(original, "n_frames", 1) != 1:
                raise HTTPException(415, "Загрузите изображение одной страницы.")
            return ImageOps.exif_transpose(original).convert("RGB")
    except Image.DecompressionBombError as error:
        raise HTTPException(413, "Разрешение должно быть до 20 мегапикселей.") from error
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise HTTPException(415, "Файл не удалось прочитать как JPG или PNG.") from error


@app.post("/ocr", response_model=OCRResult, summary="Извлечь таблицы из страницы JPG или PNG")
def ocr(
    request: Request,
    file: Annotated[UploadFile, File(description="Одна страница документа в JPG или PNG")],
):
    try:
        image = decode_upload(file.file.read(MAX_BYTES + 1))
    finally:
        file.file.close()
    with request.app.state.lock:
        return response_for(image, request.app.state.recognize)


if __name__ == "__main__":
    import paddle
    import uvicorn

    # Сбрасываем обработчики Paddle до запуска Uvicorn.
    paddle.disable_signal_handler()
    uvicorn.run(app, host="0.0.0.0", port=8000)
