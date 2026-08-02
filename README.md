# CADP

CADP is a project for academic paper page reconstruction and evaluation.\
It covers the complete pipeline from page generation, code execution, and result compilation to automatic metric evaluation and GPT metric evaluation.

The current repository defaults to the built-in sample dataset [data](./data).\
(Because the dataset is too large, only sample data is provided during the current submission period.)

## Directory Structure

- [scripts](./scripts): The project script directory, containing code related to generation, execution, compilation, and evaluation.
- [data](./data): The sample data used by default in the repository.

## Environment Requirements and Setup Process

### Requirements

- Recommended Python version: `Python 3.11`
- Python dependencies: see [requirements.txt](./requirements.txt) in the root directory
- LaTeX compilation environment: `pdflatex` is required
- Table HTML conversion: `LaTeXML` needs to be installed, and the command actually called by the project is `latexmlc`

### Create a Conda Environment

```bash
cd /path/to/CADP
conda create -n cadp python=3.11 -y
conda activate cadp
pip install -r requirements.txt
```

### Environment Check

You can use the following commands to quickly check whether the environment is available:

```bash
python --version
pdflatex --version
latexmlc --version
```

### Running Location Description

The subsequent example commands in the README are all executed by default in the repository root directory `CADP/`.

For example:

```bash
cd /path/to/CADP
python -m scripts.evaluate.convert_pdf_to_png
```

## Purpose of Each Directory

### `scripts/evaluate/`

- [project\_paths.py](./scripts/evaluate/project_paths.py): The central configuration file for project paths.
- [evaluate.py](./scripts/evaluate/evaluate.py): Reads page images, calls the generation model, and outputs `llm_result.json`.
- [run\_result.py](./scripts/evaluate/run_result.py): Extracts Python / package / LaTeX code blocks from model outputs, executes Python, compiles LaTeX, and outputs `exec_rate.json`.
- [process\_pred.py](./scripts/evaluate/process_pred.py): Extracts `figure`, `table`, `equation`, and `algorithm` elements from predicted LaTeX and outputs `element.json`.
- [compile\_pred.py](./scripts/evaluate/compile_pred.py): Compiles the predicted table and algorithm elements into separate PDF files.
- [compile\_gt.py](./scripts/evaluate/compile_gt.py): Compiles the table and algorithm elements in GT into separate PDF files.
- [gt\_tables.py](./scripts/evaluate/gt_tables.py): Converts the tables in GT into `gt_tables.json` in HTML form for automatic table evaluation.
- [pred\_tables.py](./scripts/evaluate/pred_tables.py): Converts the tables in the prediction results into `pred_tables.json` in HTML form for automatic table evaluation.
- [convert\_pdf\_to\_png.py](./scripts/evaluate/convert_pdf_to_png.py): Converts GT PDF pages into PNG images.
- [prepare\_pixel\_gt\_pages.py](./scripts/evaluate/prepare_pixel_gt_pages.py): Prepares `pixel_gt_single/` and `pixel_blank_single/` for pixel-level evaluation.
- [gt\_mineru.py](./scripts/evaluate/gt_mineru.py): Submits the GT PDFs under `pdf_data/` to MinerU, downloads and extracts the results to `pdf_mineru/`.
- [mineru.py](./scripts/evaluate/mineru.py): Submits the predicted PDFs to MinerU and downloads the parsing results.

### `scripts/metric/`

- [run\_eval\_x.py](./scripts/metric/run_eval_x.py): The entry point for automatic evaluation of tables and algorithms.
- [run\_eval\_cdm\_x.py](./scripts/metric/run_eval_cdm_x.py): The entry point for formula CDM metric evaluation.
- [run\_mineru\_eval\_x.py](./scripts/metric/run_mineru_eval_x.py): The entry point for layout and reading order evaluation based on MinerU results.
- [run\_pixel\_metric.py](./scripts/metric/run_pixel_metric.py): The entry point for pixel-level page comparison evaluation.
- [run\_all\_score.py](./scripts/metric/run_all_score.py): Aggregates the output of all metrics and generates `all_score.json`.
- [GPT\_Table.py](./scripts/metric/GPT_Table.py): GPT-based table evaluation.
- [GPT\_Layout.py](./scripts/metric/GPT_Layout.py): GPT-based layout evaluation.
- [GPT\_Chart.py](./scripts/metric/GPT_Chart.py): GPT-based chart evaluation.
- [GPT\_ALG.py](./scripts/metric/GPT_ALG.py): GPT-based algorithm pseudocode evaluation.
- [pageiou.py](./scripts/metric/pageiou.py): Implementation of the PageIoU metric.
- [reading\_order.py](./scripts/metric/reading_order.py): Implementation of the reading-order distance metric.
- [table\_metric.py](./scripts/metric/table_metric.py): Implementation of the TEDS metric.
- [algorithm\_metric.py](./scripts/metric/algorithm_metric.py): Implementation of algorithm metrics.
- [cdm\_metric.py](./scripts/metric/cdm_metric.py) and [scripts/metric/cdm](./scripts/metric/cdm): Implementations related to formula CDM.

### `data/`

This is the sample data directory included by default in the repository, and it currently contains:

- [data.json](./data/data.json): Sample page metadata.
- [data](./data/data): The source LaTeX directories corresponding to the sample pages.
- [pdf\_data](./data/pdf_data): The GT PDFs corresponding to the sample pages.

## Preparation Before Evaluation

In addition to the original data, some evaluation scripts also depend on additionally generated GT files.

Common GT derived files include:

- `table_pdf/`, `algorithm_pdf/`
  - Can be generated by [compile\_gt.py](./scripts/evaluate/compile_gt.py)
- `gt_tables.json`
  - Can be generated by [gt\_tables.py](./scripts/evaluate/gt_tables.py)
- `pixel_gt_single/`, `pixel_blank_single/`
  - Can be generated by [prepare\_pixel\_gt\_pages.py](./scripts/evaluate/prepare_pixel_gt_pages.py)
- `pdf_mineru/`
  - Can be generated by [gt\_mineru.py](./scripts/evaluate/gt_mineru.py)

The current repository includes a small sample package by default, so it does not contain all of these derived files; if you want to run a specific metric, you need to first confirm that the corresponding files have been prepared.

## Recommended Running Order

It is recommended to execute in the following order:

1. Prepare GT page images
   - Run [convert\_pdf\_to\_png.py](./scripts/evaluate/convert_pdf_to_png.py)
   ```bash
   python -m scripts.evaluate.convert_pdf_to_png
   ```
   Output: `data/img_data/`
   - If pixel-level evaluation is needed, then execute:
   ```bash
   python -m scripts.evaluate.prepare_pixel_gt_pages
   ```
   Output:
     - `data/pixel_gt_single/`
     - `data/pixel_blank_single/`
2. Call the model to generate page results
   - Set the following in [evaluate.py](./scripts/evaluate/evaluate.py):
     - `MODELS`: The list of model names to be evaluated, and the results will be written separately to `output/<model>/`
     - `BASE_URL`: The interface address of the model service
     - `API_KEY`: The key used when calling the model service
   - Run:
   ```bash
   python -m scripts.evaluate.evaluate
   ```
   - Output: `output/<model>/llm_result.json`
3. Execute predicted code and compile pages
   - Set `MODELS` in [run\_result.py](./scripts/evaluate/run_result.py)
   - Run:
   ```bash
   python -m scripts.evaluate.run_result
   ```
   - Output:
     - `output/<model>/output_pdf/`
     - `output/<model>/exec_rate.json`
4. Extract predicted elements
   - Set `MODELS` in [process\_pred.py](./scripts/evaluate/process_pred.py)
   - Run:
   ```bash
   python -m scripts.evaluate.process_pred
   ```
   - Output: `output/<model>/element.json`
5. Generate GT / predicted element-level PDFs
   - GT:
     ```bash
     python -m scripts.evaluate.compile_gt
     ```
     Output:
     - `data/table_pdf/`
     - `data/algorithm_pdf/`
   - Prediction:
     ```bash
     python -m scripts.evaluate.compile_pred
     ```
     Output:
     - `output/<model>/table_pdf/`
     - `output/<model>/algorithm_pdf/`
6. Prepare the HTML files required for automatic table evaluation
   - GT:
     ```bash
     python -m scripts.evaluate.gt_tables
     ```
     Output: `data/gt_tables.json`
   - Prediction:
     ```bash
     python -m scripts.evaluate.pred_tables
     ```
     Output: `output/<model>/pred_tables.json`
7. Prepare MinerU parsing results
   - GT:
     ```bash
     python -m scripts.evaluate.gt_mineru
     ```
     Output: `data/pdf_mineru/`
   - Prediction:
     ```bash
     python -m scripts.evaluate.mineru
     ```
     Output: `output/<model>/mineru/`
8. Run automatic metrics
   - Tables and algorithms:
     ```bash
     python -m scripts.metric.run_eval_x
     ```
     Output: `output/<model>/score_table_alg.json`
   - Formulas:
     ```bash
     python -m scripts.metric.run_eval_cdm_x
     ```
     Output: `output/<model>/score_cdm.json`
   - MinerU layout metrics:
     ```bash
     python -m scripts.metric.run_mineru_eval_x
     ```
     Output: `output/<model>/mineru_eval.json`
   - Pixel-level metrics:
     ```bash
     python -m scripts.metric.run_pixel_metric
     ```
     Output: `output/<model>/pixel_metric.json`
9. Run GPT metrics
   - Tables:
     ```bash
     python -m scripts.metric.GPT_Table
     ```
     Output: `output/<model>/LLM_gpt_table_<metric_model>.json`
   - Layout:
     ```bash
     python -m scripts.metric.GPT_Layout
     ```
     Output: `output/<model>/LLM_gpt_layout_<metric_model>.json`
   - Charts:
     ```bash
     python -m scripts.metric.GPT_Chart
     ```
     Output: `output/<model>/LLM_gpt_chart_<metric_model>.json`
   - Algorithms:
     ```bash
     python -m scripts.metric.GPT_ALG
     ```
     Output: `output/<model>/LLM_gpt_alg_<metric_model>.json`
10. Aggregate all metric results

- Run:

```bash
python -m scripts.metric.run_all_score
```

- Output: `output/<model>/all_score.json`
- Aggregates all included metrics

## Supported Evaluation Metrics

### Automatic Metrics

- Tables:
  - `TEDS`
- Algorithms:
  - `PRS`
- Formulas:
  - `CDM`
- Layout analysis:
  - `PageIoU`
  - `Reading Order`
- Page rendering:
  - `pixel similarity`

### GPT Metrics

- Table
- Layout
- Chart
- Algorithm

## Configuration Method

Most scripts currently use in-module variable configuration, and the variables that usually need to be modified include:

- `MODELS = []`
- `METRIC_MODEL = "`
- `BASE_URL = ""`
- `API_KEY = ""`
- `METRIC_BASE_URL = ""`
- `METRIC_API_KEY = ""`
