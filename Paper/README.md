# Paper

论文相关材料目录。

| 目录 | 说明 |
| --- | --- |
| `icdm2026-ieee/` | 原投稿版本：ICDM 2026，IEEEtran 会议模板（`main.tex` 为入口） |
| `journal-els-casdc/` | 换投期刊版本：Elsevier CAS 双栏模板 `cas-dc`（`main.tex` 为入口） |
| `notes/` | 内部记录与参考文件：ICDM 2026 审稿意见与修改方案、模板说明/样例 PDF |

## 编译

各目录自包含（含所需 `.cls/.sty/.bst`、`ref.bib` 与 `Figures/`），在对应目录下执行：

```powershell
# icdm2026-ieee (IEEEtran)
pdflatex main; bibtex main; pdflatex main; pdflatex main

# journal-els-casdc (Elsevier CAS double-column)
pdflatex main; bibtex main; pdflatex main; pdflatex main
```

## 备注

- `journal-els-casdc` 基于 `icdm2026-ieee` 迁移，第一/第二作者已交换（Bowen Zhang 为第一作者，Chunbo Liu 为第二作者，Zhaojun Gu 为通讯作者）。
- 编译产生的中间文件（`.aux/.log/.out/.bbl/.blg/.synctex.gz` 等）已由根目录 `.gitignore` 忽略。
