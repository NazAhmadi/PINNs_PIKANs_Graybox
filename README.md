# 🧠 Representation Meets Optimization: Training PINNs and PIKANs for Gray-Box Discovery in Systems Pharmacology

This repository contains the official implementation of the paper:

> **"Representation Meets Optimization: Training PINNs and PIKANs for Gray-Box Discovery in Systems Pharmacology"**  
> *Nazanin Ahmadi Daryakenari, et al., 2025*

We present a comprehensive benchmark of **Physics-Informed Neural Networks (PINNs)** and **Kolmogorov–Arnold Networks (PIKANs)** for gray-box system identification in pharmacokinetics (PK) and pharmacodynamics (PD) modeling. We also introduce **tanh-cPIKAN**, a novel PIKAN variant that combines Chebyshev polynomial parameterizations with bounded nonlinearities to improve training stability and accuracy.

---

## 📌 Highlights

- 🔁 **Systematic comparison** of PINNs and PIKANs on inverse modeling tasks in systems pharmacology  
- 🧩 Introduction of **tanh-cPIKAN** with Chebyshev polynomial function parameterization + tanh regularization  
- ⚙️ Benchmarks across **first-order, second-order, and hybrid optimization strategies** using JAX + Optax + Optimistix  
- 📊 Analysis of **representation vs. optimization error**  
- 🧪 Two biological case studies:  
  - Pharmacokinetics (PK) model  
  - Chemotherapy drug-response (PD) model  

---

## 🧰 Dependencies

This codebase uses the following Python libraries:

- [`jax`](https://github.com/google/jax)  
- [`optax`](https://github.com/deepmind/optax)  
- [`optimistix`](https://github.com/deepmind/optimistix)  
- `numpy`, `scipy`, `matplotlib`, `tqdm`

Install with:

```bash
pip install -r requirements.txt
