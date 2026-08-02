from pathlib import Path

EVALUATE_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = EVALUATE_DIR.parent
PACKAGE_ROOT = SCRIPTS_DIR.parent

CADP_DIR = PACKAGE_ROOT / "data"
OUTPUT_DIR = PACKAGE_ROOT / "output"
METRICS_DIR = SCRIPTS_DIR / "metric"

CADP_DATA_JSON = CADP_DIR / "data.json"
CADP_DATA_DIR = CADP_DIR / "data"
IMG_DATA_DIR = CADP_DIR / "img_data"
PDF_DATA_DIR = CADP_DIR / "pdf_data"
PDF_MINERU_DIR = CADP_DIR / "pdf_mineru"
PIXEL_GT_SINGLE_DIR = CADP_DIR / "pixel_gt_single"
PIXEL_BLANK_SINGLE_DIR = CADP_DIR / "pixel_blank_single"
GT_TABLES_JSON = CADP_DIR / "gt_tables.json"
LATEXML_TMP_ROOT = OUTPUT_DIR / "_tmp_latexml_tables"
LATEXML_LOG_DIR = OUTPUT_DIR / "_latexml_table_logs"


def model_output_dir(model: str) -> Path:
    return OUTPUT_DIR / str(model).strip()


def llm_result_path(model: str) -> Path:
    return model_output_dir(model) / "llm_result.json"


def exec_rate_path(model: str) -> Path:
    return model_output_dir(model) / "exec_rate.json"


def output_code_dir(model: str) -> Path:
    return model_output_dir(model) / "output_code"


def output_pdf_dir(model: str) -> Path:
    return model_output_dir(model) / "output_pdf"


def mineru_dir(model: str) -> Path:
    return model_output_dir(model) / "mineru"


def model_dir(model: str) -> Path:
    return model_output_dir(model)


def model_element_path(model: str) -> Path:
    return model_dir(model) / "element.json"


def model_pred_tables_path(model: str) -> Path:
    return model_dir(model) / "pred_tables.json"
