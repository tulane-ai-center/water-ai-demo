# Water AI Demo

A demo of using AI to generate an exploratory data analysis (EDA) of DFT outputs. The example
is a small, local web app that compares water molecules across hydrated compounds, starting from
optimized VASP-style geometry files.

The app identifies H₂O sites in each structure, calculates O–H bond lengths and H–O–H angles
using periodic (minimum-image) geometry, and offers interactive views of the distributions,
relationships, aligned molecules, and local 3D environments, plus CSV and JSON exports.

**The bundled data is synthetic.** The ten structures in `synthetic_dft_structures/` are
geometry-only fixtures built to exercise the analysis. They are not results of real DFT
calculations and carry no chemical meaning.

## Contents

- `water_eda/`: the Streamlit app, analysis package, tests, and requirements.
- `synthetic_dft_structures/`: the sample dataset, with a manifest and a reference geometry file
  used only for testing.
- `water_molecule_eda_spec.md`: the specification the app was built from.

## Quick start

```bash
cd water_eda
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/streamlit run streamlit_app.py
```

Then open http://localhost:8501 and click **Load sample dataset**. Run the tests with
`.venv/bin/python -m pytest`.

See [water_eda/README.md](water_eda/README.md) for the full guide: uploading your own structures,
the analysis definitions, the views, and limitations.
