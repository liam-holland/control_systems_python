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

    S_d = 151e-4 # Piston area (m^2)
    M_ms = 14.67e-3 # Moving mass of the coil (kg)
    R_ms = 1.31 # Mechanical resistance (Ns s^-1)
    C_mc = 242.35e-6 # Mechanical compliance (m N^-1)
    Bl = 5.98 # Force factor (N A^-1)
    rho = 1.2 # Density of air (kg m^-3)
    c = 344 # Speed of sound in air (m s^-1)

    Z_0 = rho*c # Charactaristic impedance of air (unitless)
    mu = 0.15 # Reduction factor

    # The target resistance, this can be set by the user. Fo case A, use R_ms / 8. For B, rho*c/8. For C, use rho*c
    R_st = Z_0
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
def _(Z_s, c, ct, np, rho):
    # Frequency vector (Hz) matching Fig. 3 / Fig. 7 in the paper
    freqs = np.logspace(np.log10(16), np.log10(1000), 500)
    s_jw = 1j * 2 * np.pi * freqs

    # Evaluate achieved specific acoustic impedance Z_s(j*2*pi*f)
    Z_s_jw = ct.evalfr(Z_s, s_jw)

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
def _(Z_st, ct):
    Z_st_plot = ct.bode_plot(Z_st)
    Z_st_plot.__getattribute__("figure")
    return


@app.cell
def _(ct, omega_s):
    # Convert it into a discete format
    T_s = 44100
    omega_z = ct.sample_system(omega_s,T_s,method="bilinear")
    return (omega_z,)


@app.cell
def _(omega_z):
    print(omega_z)
    return


@app.cell
def _(ct, np):
    # Define a functions to get the difference equation


    def tf_to_difference_eq(sys_d):
        if not ct.isdtime(sys_d, strict=True):
            raise ValueError("System must be discrete-time (dt > 0 or dt=True).")

        # Extract 1D coefficient arrays for a SISO system
        num, den = ct.tfdata(sys_d)
        b = np.squeeze(num)
        a = np.squeeze(den)

        # Ensure 1D arrays even if single scalar
        b = np.atleast_1d(b)
        a = np.atleast_1d(a)

        # Normalize so the leading denominator coefficient a[0] is 1
        b = b / a[0]
        a = a / a[0]

        n = len(a) - 1  # Order of denominator (highest power of z)
        m = len(b) - 1  # Order of numerator
        delay_offset = n - m

        terms = []

        # Output feedback terms (-a_j * y[k - j])
        for j in range(1, n + 1):
            if not np.isclose(a[j], 0):
                terms.append(f"{-a[j]:+.4g}*y[k-{j}]")

        # Input feedforward terms (+b_i * u[k - delay])
        for i in range(m + 1):
            if not np.isclose(b[i], 0):
                lag = delay_offset + i
                u_term = "u[k]" if lag == 0 else f"u[k-{lag}]"
                terms.append(f"{b[i]:+.4g}*{u_term}")

        rhs = " ".join(terms).lstrip("+")
        return f"y[k] = {rhs}"

    return (tf_to_difference_eq,)


@app.cell
def _(omega_z, tf_to_difference_eq):
    print(tf_to_difference_eq(omega_z))
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
