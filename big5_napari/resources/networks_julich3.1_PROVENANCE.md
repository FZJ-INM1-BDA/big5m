# Yeo networks per Julich-Brain area (`networks_julich3.1.csv`)

Draft from `tools/network_assignment.py` in big5-tools; to be reviewed in
`review_network` (which the plugin prefers when set).

- Networks: Yeo et al. (2011), J Neurophysiol 106:1125-1165, seven
  networks, 1000 subjects, volume `Yeo2011_7Networks_N1000.split_
  components.FSL_MNI152_1mm` from the CBIG repository (ThomasYeoLab),
  components merged into their networks.
- Space: FSL MNI152 (NLin6Asym) resampled into MNI152 2009c asym with
  TemplateFlow's `tpl-MNI152NLin2009cAsym_from-MNI152NLin6Asym_mode-image_xfm.h5`,
  nearest neighbour (ANTs).
- Areas: Julich-Brain julich 3.1, probability maps in MNI152
  2009c via siibra. Share of a network = the part of the area's
  probability mass inside it. Left and right are pooled for
  `network`; `network_left`/`network_right` per side.
- `network`: the network with most of the in-network mass if at least 50% of it, else `mixed`;
  empty if less than 30% of the mass lies in any network (`coverage`), as for subcortical areas.

## Counts

- (none): 66
- Default mode: 20
- Dorsal attention: 12
- Frontoparietal control: 21
- Limbic: 9
- Salience / ventral attention: 20
- Somatomotor: 26
- Visual: 21
- mixed: 12
