import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import control as ct
    import numpy as np 
    import matplotlib.pyplot as plt
    import sympy as sp

    from math import pi

    return ct, mo, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This is taken from the paper "Broadband Low-Frequency Electroacoustic Absorbers Through Hybrid Sensor-/ShuntBased Impedance Control" by Rivet
    """)
    return


@app.cell
def _():
    # Theile Small parameters of the driver

    S_d = 151e-4 # Piston area (cm^2)
    mu = 0.5 # Reduction factor
    M_ms = 14.67e-3 # Moving mass of the coil (g)
    R_ms = 1.31 # Mechanical resistance (Ns s^-1)
    C_mc = 242.35e-6 # Mechanical compliance (um N^-1)
    Bl = 5.98 # Force factor (N A^-1)
    rho = 1.2 # Density of air (kg m^-3)
    c = 344 # Speed of sound in air (m s^-1)

    # The target resistance, this can be set by the user. Fo case A, use R_ms / 8. For B, rho*c/8. For C, use rho*c
    R_st = R_ms / 8
    return Bl, C_mc, M_ms, R_ms, R_st, S_d, c, mu, rho


@app.cell
def _(ct):
    # Use the control package to define a transfer function
    s = ct.tf('s')
    return (s,)


@app.cell
def _(C_mc, M_ms, R_ms, R_st, S_d, mu, s):
    # Define the target impedance
    Z_st = s * (mu * M_ms / S_d) + R_st + mu/(s * S_d * C_mc)

    # Mechanical impedance of closed box system
    Z_m = s*M_ms + R_ms + 1/(s*C_mc)
    return Z_m, Z_st


@app.cell
def _(Bl, S_d, Z_m, Z_st):
    # Now we can define the transfer function
    omega_s = (S_d * Z_st - Z_m)/(Bl * Z_st)
    return (omega_s,)


@app.cell
def _(Bl, S_d, Z_m, omega_s):
    # Achieved impedance
    Z_s = Z_m/(S_d - Bl*omega_s)
    return (Z_s,)


@app.cell
def _(Z_s, c, np, rho):
    # Frequency vector (Hz) matching Fig. 3 / Fig. 7 in the paper
    freqs = np.logspace(np.log10(16), np.log10(1000), 500)
    s_jw = 1j * 2 * np.pi * freqs

    # Evaluate achieved specific acoustic impedance Z_s(j*2*pi*f)
    Z_s_jw = Z_s(s_jw)  # or ct.evalfr(Z_s, s_jw)

    # Characteristic acoustic impedance of air
    Z_c = rho * c

    # Eq. (5): achieved normal-incidence sound absorption coefficient
    r_coeff = (Z_s_jw - Z_c) / (Z_s_jw + Z_c)
    alpha = 1.0 - np.abs(r_coeff) ** 2

    return alpha, freqs


@app.cell
def _(alpha, freqs, plt):
    ## Plot the figures
    fig, ax = plt.subplots()
    ax.semilogx(freqs, alpha)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Sound absorption coefficient")
    ax.set_ylim(0, 1.05)
    ax.grid(True, which="both")
    plt.show()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
