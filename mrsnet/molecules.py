# mrsnet/metabolites.py - MRSNet - metabolites
#
# SPDX-FileCopyrightText: Copyright (C) 2019 Max Chandler, PhD student at Cardiff University
# SPDX-FileCopyrightText: Copyright (C) 2020-2025 Frank C Langbein <frank@langbein.org>, Cardiff University
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Metabolite definitions and name conversion utilities for MRSNet.

This module provides standardized metabolite names and conversion functions
for use throughout the MRSNet package.
"""

# Molecule names understood by MRNet; mapping long-name to range of short-names.
# Preferred short name is the first in the array, e.g. for myo-inositol 'MyI' will be chosen over 'mi'
NAMES = {
  'Alanine': ['ala'],
  'Aspartate': ['asp'],
  'Creatine': ['Cr', 'cre'],
  'xCreatine_1': ['xCr1'],
  'Choline-truncated': ['Cho'],
  'DSS': ['DSS'],
  'GABA': ['GABA'],
  'xGABA1': ['xGABA1'],
  'xGABA2': ['xGABA2'],
  'xGABA3': ['xGABA3'],
  'xGABA4': ['xGABA4'],
  'xGABA5': ['xGABA5'],
  'xGABA6': ['xGABA6'],
  'Glycerophosphocholine': ['GPC'],
  'Glutamate': ['Glu'],
  'xGlutamate_1': ['xGlu1'],
  'xGlutamate_2': ['xGlu2'],
  'Glutamine': ['Gln'],
  'xGlutamine_1': ['xGln1'],
  'xGlutamine_2': ['xGln2'],
  'GlutaX': ['GlX'],
  'Glutathione': ['gsh'],
  'Glycine': ['Gly'],
  'Water': ['H2O'],
  'Lactate': ['Lac'],
  'Myo-Inositol': ['MyI', 'mi', 'ins'],
  'N-Acetylaspartate': ['NAA'],
  'xN-Acetylaspartate_1': ['xNAA1'],
  'N-Acetylaspartylglutamic': ['NAAG'],
  'NAAG-truncated-siemens': ['NAAG-SIE'],
  'Phosphocholine': ['PCh'],
  'Phosphocreatine': ['PCr'],
  'Scyllo-Inositol': ['scyllo'],
  'Taurine': ['Tau'],
  'Formate': ['formate'],
}

# B0 correction metabolites with reference peak location
# Priority list - first metabolite peak found is used
B0_CORRECTION = [ ('NAA', -2.01),
                  ('Cr', -3.015),
                  ('xNAA1', -2.01),
                  ('xCr1', -3.015)]

WATER_REFERENCE = -4.75           # Temperature dependant, avoid using if at all possible
GYROMAGNETIC_RATIO = 42.577478518 # 1H (MHz/T) : https://physics.nist.gov/cgi-bin/cuu/Value?gammapbar

def convert_names(molecules, shorten=False):
  """Standardize molecule names to short or long form.

  Converts a list of metabolite names to their standardized form.
  Names are case-insensitive and can be either short or long form.

  Parameters
  ----------
      molecules (list): List of metabolite names to convert
      shorten (bool, optional): If True, convert to short names.
                               If False, convert to long names. Defaults to False.

  Returns
  -------
      list: List of standardized metabolite names

  Raises
  ------
      RuntimeError: If a metabolite name is not recognized
  """
  # Standardise molecule names to short or long form
  new_names = []
  for name in molecules:
    name = name.lower()
    new_name = None
    for long_name in NAMES:
      if long_name.lower() == name:
        new_name = NAMES[long_name][0] if shorten else long_name
        break
      for short_name in NAMES[long_name]:
        if short_name.lower() == name:
          new_name = NAMES[long_name][0] if shorten else long_name
          break
    if new_name is None:
      raise RuntimeError('Metabolite name "' + name + '" invalid')
    new_names.append(new_name)
  return new_names

# Spin-system variants of a metabolite (simulated from MRSNet-spinSystems.mat) and the metabolite they stand for.
VARIANTS = {'xCr1': 'Cr', 'xGABA1': 'GABA', 'xGABA2': 'GABA', 'xGABA3': 'GABA', 'xGABA4': 'GABA',
            'xGABA5': 'GABA', 'xGABA6': 'GABA', 'xGlu1': 'Glu', 'xGlu2': 'Glu', 'xGln1': 'Gln', 'xGln2': 'Gln',
            'xNAA1': 'NAA'}

def standard_variant_name(name):
  """Return the short name of the metabolite a name stands for (xGABA1 -> GABA, GABA -> GABA)."""
  short = short_name(name)
  return VARIANTS.get(short, short)

def short_name(names):
  """Get standard short molecule name(s).

  Convenience function to convert metabolite names to their short form.

  Parameters
  ----------
      names (str or list): Single metabolite name or list of names

  Returns
  -------
      str or list: Short name(s) corresponding to input
  """
  # Standard short molecule name
  if isinstance(names,list):
    return convert_names(names, shorten=True)
  return convert_names([names], shorten=True)[0]

def long_name(names):
  """Get standard long molecule name(s).

  Convenience function to convert metabolite names to their long form.

  Parameters
  ----------
      names (str or list): Single metabolite name or list of names

  Returns
  -------
      str or list: Long name(s) corresponding to input
  """
  # Standard long molecule name
  if isinstance(names,list):
    return convert_names(names)
  return convert_names([names])[0]
