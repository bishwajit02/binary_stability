"""
Physical constants for the binary evolution ML pipeline.
All values in SI units unless explicitly stated.
"""

# Gravitational constant (m^3 kg^-1 s^-2)
G = 6.674e-11

# Solar mass (kg)
M_SUN = 1.989e30

# Solar radius (m)
R_SUN = 6.957e8

# Astronomical Unit (m)
AU = 1.496e11

# Parsec (m)
PC = 3.086e16

# Speed of light (m/s)
C = 2.998e8

# Seconds per year
SEC_PER_YEAR = 3.156e7

# Seconds per day
SEC_PER_DAY = 86400.0

# km/s to m/s
KMS_TO_MS = 1e3

# mas/yr to rad/s  (proper motion unit conversion)
MAS_PER_YR_TO_RAD_PER_SEC = (1e-3 / 3600.0) * (3.14159265358979 / 180.0) / SEC_PER_YEAR

# Critical magnetic field for braking (Gauss) — Skumanich / RJV model reference
B_CRIT_DEFAULT = 1e3

# Dimensionless magnetic braking efficiency constant (kappa)
KAPPA_DEFAULT = 0.03

# Stability dissipation coupling constant (gamma)
GAMMA_DEFAULT = 1.0

# Minimum significance threshold for orbital solutions
MIN_SIGNIFICANCE = 5.0

# Eccentricity physical bounds
ECCENTRICITY_MIN = 0.0
ECCENTRICITY_MAX = 0.9999

# Inclination physical bounds (degrees)
INCLINATION_MIN = 0.0
INCLINATION_MAX = 180.0

# Minimum period (days) — sub-hour orbits are unphysical for main-sequence binaries
PERIOD_MIN_DAYS = 0.1

# Log-safe epsilon to prevent log(0)
LOG_EPSILON = 1e-10

# Solution type encoding
SOLUTION_TYPE_ENCODING = {
    "SB1": 0,
    "AstroSpectroSB1": 1,
    "EclipsingBinary": 2,
    "Orbital": 3,
    "OrbitalAlternative": 4,
}