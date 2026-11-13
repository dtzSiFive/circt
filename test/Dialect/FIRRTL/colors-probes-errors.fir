; RUN: circt-translate -import-firrtl -verify-diagnostics -split-input-file %s

; A probe's layer parameter must be comparable with the colors of the data it
; probes: the two say when the probe exists, and sibling layers have no join.
FIRRTL version 7.0.0
circuit Test:
  layer DV, bind:
  layer Debug, bind:
  public module Test:
    skip
  module Child:
    ; expected-error @below {{probe layer @Debug is incomparable with the layer color @DV of the probed data}}
    output p : Probe<UInt<8> color DV, Debug>
