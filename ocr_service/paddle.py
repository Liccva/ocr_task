from .grid import refine_tables
from .models import DETECTOR, MODEL_DIR, RECOGNIZER, TABLE_DETECTOR, TABLE_STRUCTURE


def create_table_recognizer():
    import numpy as np
    from paddlex.inference import PaddlePredictorOption, create_pipeline, load_pipeline_config

    config = load_pipeline_config("table_recognition")
    config["use_doc_preprocessor"] = False

    table_modules = config["SubModules"]
    ocr_modules = config["SubPipelines"]["GeneralOCR"]["SubModules"]
    for module, model in (
        (table_modules["LayoutDetection"], TABLE_DETECTOR),
        (table_modules["TableStructureRecognition"], TABLE_STRUCTURE),
        (ocr_modules["TextDetection"], DETECTOR),
        (ocr_modules["TextRecognition"], RECOGNIZER),
    ):
        module.update(model_name=model, model_dir=str(MODEL_DIR / model))

    pipeline = create_pipeline(
        config=config,
        device="cpu",
        pp_option=PaddlePredictorOption(run_mode="paddle", cpu_threads=2),
    )

    def recognize(image):
        array = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        result = next(pipeline.predict(array, use_ocr_results_with_table_cells=False))
        return refine_tables(array, result)

    return recognize
