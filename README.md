# QualiSense — Intelligent QC Assistant

A Python and Streamlit decision-support prototype built for medical-device manufacturing quality inspection, aligned with **ISO 13485:2016** and **ISO 14971:2019** quality and risk management concepts.

## Live App
- **Streamlit App:** [https://rifayarahman2014-glitch-qualisense-app-2jzbq1.streamlit.app](https://rifayarahman2014-glitch-qualisense-app-2jzbq1.streamlit.app)

## Overview
QualiSense helps Quality Control (QC) engineers inspect tabular quality datasheets (`.csv`, `.xlsx`, `.xls`) and surface statistical observations and anomalies for human review before disposition or Corrective and Preventive Action (CAPA) decisions.

## Key Capabilities
- **Datasheet Upload & Inspection:** Supports `.csv`, `.xlsx`, and `.xls` quality inspection files without overwriting the original file on disk.
- **Statistical & Defect Analysis:** Uses modular Python components (`modules/`) to inspect distributions, flag potential outliers, and support quality evaluation workflows.
- **Decision-Support Framing:** Highlights statistical signals to assist QC engineers while keeping final disposition, compliance, and CAPA sign-off with qualified personnel.

## Project Structure
- `app.py` — Main Streamlit application entry point and UI workflow
- `modules/` — Modular quality inspection and analytical logic
- `requirements.txt` — Python package dependencies

## Run Locally
```bash
git clone [https://github.com/rifayarahman2014-glitch/QualiSense.git](https://github.com/rifayarahman2014-glitch/QualiSense.git)
cd QualiSense
pip install -r requirements.txt
streamlit run app.py
