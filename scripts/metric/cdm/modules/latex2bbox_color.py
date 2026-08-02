import json
import logging
import os
import subprocess
from threading import Timer

import numpy as np
from PIL import Image, ImageDraw

from .latex_processor import normalize_latex, token_add_color_RGB
from .tokenize_latex.tokenize_latex import tokenize_latex


tabular_template = r"""
\documentclass[12pt]{article}
\usepackage[landscape]{geometry}
\usepackage{geometry}
\geometry{a<PaperSize>paper,scale=0.98}
\pagestyle{empty}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{amssymb}
\usepackage{upgreek}
\usepackage{amsmath}
\usepackage{xcolor}
\begin{document}
\makeatletter
\renewcommand*{\@textcolor}[3]{%%
  \protect\leavevmode
  \begingroup
    \color#1{#2}#3%%
  \endgroup
}
\makeatother
\begin{displaymath}
%s
\end{displaymath}
\end{document}
"""


formular_template = r"""
\documentclass[12pt]{article}
\usepackage[landscape]{geometry}
\usepackage{geometry}
\geometry{a<PaperSize>paper,scale=0.98}
\pagestyle{empty}
\usepackage{amsmath}
\usepackage{upgreek}
\usepackage{amssymb}
\usepackage{xcolor}
\begin{document}
\makeatletter
\renewcommand*{\@textcolor}[3]{%%
  \protect\leavevmode
  \begingroup
    \color#1{#2}#3%%
  \endgroup
}
\makeatother
\begin{displaymath}
%s
\end{displaymath}
\end{document}
"""


def run_cmd(cmd, timeout_sec=30, temp_dir=None):
    env = os.environ.copy()
    if temp_dir:
        env["TMPDIR"] = temp_dir
        env["TMP"] = temp_dir
        env["TEMP"] = temp_dir
        env["MAGICK_TMPDIR"] = temp_dir
        env["TEXMFCACHE"] = temp_dir
        env["TEXMFVAR"] = temp_dir

    proc = subprocess.Popen(
        cmd,
        shell=True,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    kill_proc = lambda p: p.kill()
    timer = Timer(timeout_sec, kill_proc, [proc])
    try:
        timer.start()
        stdout, stderr = proc.communicate()
    finally:
        timer.cancel()

    return proc.returncode, stdout or "", stderr or ""


def convert_pdf2img(pdf_filename, png_filename, temp_dir=None):
    try:
        import fitz
    except Exception:
        fitz = None

    if fitz is not None:
        doc = fitz.open(pdf_filename)
        try:
            page = doc.load_page(0)
            scale = 200.0 / 72.0
            mat = fitz.Matrix(scale, scale)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            pix.save(png_filename)
            return
        finally:
            doc.close()

    cmd = f'magick -density 200 -quality 100 "{pdf_filename}" "{png_filename}"'
    run_cmd(cmd, temp_dir=temp_dir)


def crop_image(image_path, pad=8):
    img = Image.open(image_path).convert("L")
    img_data = np.asarray(img, dtype=np.uint8)
    nnz_inds = np.where(img_data != 255)
    if len(nnz_inds[0]) == 0:
        y_min = 0
        y_max = 10
        x_min = 0
        x_max = 10
    else:
        y_min = int(np.min(nnz_inds[0]))
        y_max = int(np.max(nnz_inds[0]))
        x_min = int(np.min(nnz_inds[1]))
        x_max = int(np.max(nnz_inds[1]))

    rgb = Image.open(image_path).convert("RGB")
    w, h = rgb.size
    left = max(0, x_min - pad)
    top = max(0, y_min - pad)
    right = min(w, x_max + pad)
    bottom = min(h, y_max + pad)
    rgb.crop((left, top, right, bottom)).save(image_path)


def extrac_bbox_from_color_image(image_path, color_list):
    img = Image.open(image_path).convert("RGB")
    w, _ = img.size
    pixels = list(img.getdata())

    bbox_list = []
    for target_color in color_list:
        target_pixels = [i for i, pixel in enumerate(pixels) if pixel == target_color]
        x_list = []
        y_list = []
        for idx in target_pixels:
            x_list.append(idx % w)
            y_list.append(idx // w)
        try:
            y_min, y_max = min(y_list), max(y_list)
            x_min, x_max = min(x_list), max(x_list)
            bbox_list.append([x_min - 1, y_min - 1, x_max + 1, y_max + 1])
        except Exception:
            bbox_list.append([])
            continue

    img = img.convert("L")
    img_bw = img.point(lambda x: 255 if x == 255 else 0, "1")
    img_bw.convert("RGB").save(image_path)
    return bbox_list


def _compile_tex(tex_filename, temp_dir, basename):
    tex_path = tex_filename.replace("\\", "/")
    out_dir = temp_dir.replace("\\", "/")
    commands = [
        f'xelatex -interaction=nonstopmode -output-directory="{out_dir}" "{tex_path}"',
        f'pdflatex -interaction=nonstopmode -output-directory="{out_dir}" "{tex_path}"',
    ]
    last_err = ""
    for cmd in commands:
        rc, _, stderr = run_cmd(cmd, temp_dir=temp_dir)
        if rc == 0:
            return True
        last_err = stderr
    logging.info(f"ERROR, Compile tex failed: {basename}; {last_err[:500]}")
    return False


def latex2bbox_color(input_arg):
    latex, basename, output_path, temp_dir, total_color_list = input_arg
    template = tabular_template if "tabular" in latex else formular_template
    basename = basename.replace(".jpg", "")
    output_bbox_path = os.path.join(output_path, "bbox", basename + ".jsonl")
    output_vis_path = os.path.join(output_path, "vis", basename + ".png")
    output_base_path = os.path.join(output_path, "vis", basename + "_base.png")

    if (
        os.path.exists(output_bbox_path)
        and os.path.exists(output_vis_path)
        and os.path.exists(output_base_path)
    ):
        return

    try:
        latex = latex.replace("\n", " ")
        latex = latex.replace(r"\%", "<PERCENTAGETOKEN>")
        ret, new_latex = tokenize_latex(
            latex, middle_file=os.path.join(temp_dir, basename + ".txt")
        )
        if not (ret and new_latex):
            logging.info(f"ERROR, Tokenize latex failed: {basename}.")
            new_latex = latex
        new_latex = new_latex.replace("< P E R C E N T A G E T O K E N >", r"\%")

        latex = normalize_latex(new_latex)
        token_list = []
        l_split = latex.strip().split(" ")
        color_list = total_color_list[0 : len(l_split)]

        idx = 0
        while idx < len(l_split):
            l_split, idx, token_list = token_add_color_RGB(l_split, idx, token_list)

        rgb_latex = " ".join(l_split)
        for idx, color in enumerate(color_list):
            r, g, b = color
            rgb_latex = rgb_latex.replace(f"<color_{idx}>", f"{r},{g},{b}")

        if len(token_list) > 1300:
            paper_size = 3
        elif len(token_list) > 600:
            paper_size = 4
        else:
            paper_size = 5
        final_latex = template.replace("<PaperSize>", str(paper_size)) % rgb_latex

    except Exception as exc:
        logging.info(f"ERROR, Preprocess latex failed: {basename}; {exc}.")
        return

    pre_name = (
        output_path.replace("/", "_").replace("\\", "_").replace(".", "_")
        + "_"
        + basename
    )
    tex_filename = os.path.join(temp_dir, pre_name + ".tex")
    log_filename = os.path.join(temp_dir, pre_name + ".log")
    aux_filename = os.path.join(temp_dir, pre_name + ".aux")

    with open(tex_filename, "w", encoding="utf-8") as handle:
        handle.write(final_latex)

    compiled = _compile_tex(tex_filename, temp_dir, basename)
    try:
        os.remove(tex_filename)
        os.remove(log_filename)
        os.remove(aux_filename)
    except Exception:
        pass

    if not compiled:
        return

    pdf_filename = tex_filename[:-4] + ".pdf"
    if not os.path.exists(pdf_filename):
        logging.info(f"ERROR, Compile pdf failed: {pdf_filename}")
        return

    convert_pdf2img(pdf_filename, output_base_path, temp_dir=temp_dir)
    os.remove(pdf_filename)

    crop_image(output_base_path)
    bbox_list = extrac_bbox_from_color_image(output_base_path, color_list)
    vis = Image.open(output_base_path)
    draw = ImageDraw.Draw(vis)

    with open(output_bbox_path, "w", encoding="utf-8") as handle:
        for token, box in zip(token_list, bbox_list):
            item = {"bbox": box, "token": token}
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

            if not box:
                continue
            x_min, y_min, x_max, y_max = box
            draw.rectangle(
                [x_min, y_min, x_max, y_max], fill=None, outline=(0, 250, 0), width=1
            )
            try:
                draw.text((x_min, y_min), token, (250, 0, 0))
            except Exception:
                pass

    vis.save(output_vis_path)
