// RUN: circt-opt %s | circt-opt | FileCheck %s

// A probe of colored hardware is a colored probe.  The color of a probe is the
// join of its layer parameter with the floor color of the data it probes, so
// probing colored hardware colors the probe, and the parameter can only
// restrict it further.  `Probe<T color C>` and `Probe<T, C>` are one type,
// kept with the floor in the layer and only deeper colors on the leaves.

firrtl.circuit "Test" {
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
  }

  firrtl.module @Test() {}

  // Probing colored hardware gives a probe of its color.
  // CHECK-LABEL: firrtl.module private @Send
  // CHECK-SAME: out %p: !firrtl.probe<uint<8>, @DV>
  firrtl.module private @Send(out %p: !firrtl.probe<colored<uint<8>, @DV>>) {
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    // CHECK: %[[R:.+]] = firrtl.ref.send %w : !firrtl.colored<uint<8>, @DV>
    %r = firrtl.ref.send %w : !firrtl.colored<uint<8>, @DV>
    // CHECK: firrtl.ref.define %p, %[[R]] : !firrtl.probe<uint<8>, @DV>
    firrtl.ref.define %p, %r : !firrtl.probe<colored<uint<8>, @DV>>
  }

  // Resolving a colored probe needs the layer, exactly as resolving a probe
  // with the layer written in its parameter does.  The value it reads stands
  // where the layer is enabled, so its type need not repeat the color.
  // CHECK-LABEL: firrtl.module @Resolve
  firrtl.module @Resolve() {
    %foo_p = firrtl.instance foo @Send(out p: !firrtl.probe<colored<uint<8>, @DV>>)
    firrtl.layerblock @DV {
      // CHECK: firrtl.ref.resolve %foo_p : !firrtl.probe<uint<8>, @DV>
      %v = firrtl.ref.resolve %foo_p : !firrtl.probe<colored<uint<8>, @DV>>
      %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
      firrtl.connect %w, %v : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    }
  }

  // A module with the layer enabled resolves without a layerblock.
  // CHECK-LABEL: firrtl.module @ResolveUnderEnabledLayer
  firrtl.module @ResolveUnderEnabledLayer() attributes {layers = [@DV]} {
    %foo_p = firrtl.instance foo @Send(out p: !firrtl.probe<colored<uint<8>, @DV>>)
    // CHECK: firrtl.ref.resolve %foo_p
    %v = firrtl.ref.resolve %foo_p : !firrtl.probe<colored<uint<8>, @DV>>
  }

  // The floor of a mixed aggregate is the color the whole value is known to
  // exist under: a bundle with one uncolored field has an uncolored floor.
  // CHECK-LABEL: firrtl.module private @Mixed
  firrtl.module private @Mixed(out %p: !firrtl.probe<bundle<a: uint<8>, b: colored<uint<8>, @DV>>>) {
    %w = firrtl.wire : !firrtl.bundle<a: uint<8>, b: colored<uint<8>, @DV>>
    // CHECK: firrtl.ref.send %w
    %r = firrtl.ref.send %w : !firrtl.bundle<a: uint<8>, b: colored<uint<8>, @DV>>
    firrtl.ref.define %p, %r : !firrtl.probe<bundle<a: uint<8>, b: colored<uint<8>, @DV>>>
  }

  // A projection of that probe is colored by the field it projects, so the
  // uncolored field is readable everywhere and the colored one is not.  This
  // per-field precision is what keeping the color in the data buys.
  // CHECK-LABEL: firrtl.module @MixedRead
  firrtl.module @MixedRead() {
    %foo_p = firrtl.instance foo @Mixed(out p: !firrtl.probe<bundle<a: uint<8>, b: colored<uint<8>, @DV>>>)
    // CHECK: firrtl.ref.sub %foo_p[0]
    %a = firrtl.ref.sub %foo_p[0] : !firrtl.probe<bundle<a: uint<8>, b: colored<uint<8>, @DV>>>
    // CHECK: firrtl.ref.resolve %{{.+}} : !firrtl.probe<uint<8>>
    %va = firrtl.ref.resolve %a : !firrtl.probe<uint<8>>
    firrtl.layerblock @DV {
      // CHECK: firrtl.ref.sub %foo_p[1]
      %b = firrtl.ref.sub %foo_p[1] : !firrtl.probe<bundle<a: uint<8>, b: colored<uint<8>, @DV>>>
      // CHECK: firrtl.ref.resolve %{{.+}} : !firrtl.probe<uint<8>, @DV>
      %vb = firrtl.ref.resolve %b : !firrtl.probe<colored<uint<8>, @DV>>
    }
  }

  // A cast may add color to the data, the way it may add the layer parameter.
  // CHECK-LABEL: firrtl.module @CastGainsColor
  firrtl.module @CastGainsColor() {
    %w = firrtl.wire : !firrtl.uint<8>
    %r = firrtl.ref.send %w : !firrtl.uint<8>
    // CHECK: firrtl.ref.cast %{{.+}} : (!firrtl.probe<uint<8>>) -> !firrtl.probe<uint<8>, @DV>
    %s = firrtl.ref.cast %r : (!firrtl.probe<uint<8>>) -> !firrtl.probe<colored<uint<8>, @DV>>
    // A deeper color is still a gain.
    // CHECK: firrtl.ref.cast %{{.+}} : (!firrtl.probe<uint<8>, @DV>) -> !firrtl.probe<uint<8>, @DV::@Trace>
    %t = firrtl.ref.cast %s : (!firrtl.probe<colored<uint<8>, @DV>>) -> !firrtl.probe<colored<uint<8>, @DV::@Trace>>
  }

  // The layer parameter survives as a restriction: it may name a layer below
  // the color of the data, and the probe's color is then the deeper of the two.
  // CHECK-LABEL: firrtl.module @ParameterRestricts
  firrtl.module @ParameterRestricts() {
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    %r = firrtl.ref.send %w : !firrtl.colored<uint<8>, @DV>
    // CHECK: firrtl.ref.cast %{{.+}} -> !firrtl.probe<uint<8>, @DV::@Trace>
    %s = firrtl.ref.cast %r : (!firrtl.probe<colored<uint<8>, @DV>>) -> !firrtl.probe<colored<uint<8>, @DV>, @DV::@Trace>
    firrtl.layerblock @DV {
      firrtl.layerblock @DV::@Trace {
        // CHECK: firrtl.ref.resolve
        %v = firrtl.ref.resolve %s : !firrtl.probe<colored<uint<8>, @DV>, @DV::@Trace>
      }
    }
  }

  // Forcing colored hardware is allowed from a context under the same layer.
  // CHECK-LABEL: firrtl.module @Force
  firrtl.module @Force(in %clock: !firrtl.clock, in %en: !firrtl.uint<1>) {
    // CHECK: firrtl.wire forceable : !firrtl.colored<uint<8>, @DV>, !firrtl.rwprobe<uint<8>, @DV>
    %w, %wp = firrtl.wire forceable : !firrtl.colored<uint<8>, @DV>, !firrtl.rwprobe<colored<uint<8>, @DV>>
    firrtl.layerblock @DV {
      %v = firrtl.constant 3 : !firrtl.colored<uint<8>, @DV>
      // CHECK: firrtl.ref.force %clock, %en, %{{.+}}, %{{.+}} : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<uint<8>, @DV>, !firrtl.colored<uint<8>, @DV>
      firrtl.ref.force %clock, %en, %wp, %v : !firrtl.clock, !firrtl.uint<1>, !firrtl.rwprobe<colored<uint<8>, @DV>>, !firrtl.colored<uint<8>, @DV>
    }
  }

  // An rwprobe named by an inner symbol must be spelled with the color of the
  // target: an uncolored rwprobe of colored hardware is a type mismatch, so
  // there is no uncolored handle to write through.
  // CHECK-LABEL: firrtl.module @RWProbeOfInnerSym
  firrtl.module @RWProbeOfInnerSym(in %en: !firrtl.uint<1>) {
    %w = firrtl.wire sym @w : !firrtl.colored<uint<8>, @DV>
    // CHECK: firrtl.ref.rwprobe <@RWProbeOfInnerSym::@w> : !firrtl.rwprobe<uint<8>, @DV>
    %p = firrtl.ref.rwprobe <@RWProbeOfInnerSym::@w> : !firrtl.rwprobe<colored<uint<8>, @DV>>
    firrtl.layerblock @DV {
      %v = firrtl.constant 3 : !firrtl.colored<uint<8>, @DV>
      // CHECK: firrtl.ref.force_initial
      firrtl.ref.force_initial %en, %p, %v : !firrtl.uint<1>, !firrtl.rwprobe<colored<uint<8>, @DV>>, !firrtl.colored<uint<8>, @DV>
    }
  }

  // A deeper context is under the layer too, so it may force as well.
  // CHECK-LABEL: firrtl.module @ForceFromDeeperLayer
  firrtl.module @ForceFromDeeperLayer(in %clock: !firrtl.clock, in %en: !firrtl.uint<1>) {
    %w, %wp = firrtl.wire forceable : !firrtl.colored<uint<8>, @DV>, !firrtl.rwprobe<colored<uint<8>, @DV>>
    firrtl.layerblock @DV {
      firrtl.layerblock @DV::@Trace {
        %v = firrtl.constant 3 : !firrtl.colored<uint<8>, @DV>
        // CHECK: firrtl.ref.force_initial
        firrtl.ref.force_initial %en, %wp, %v : !firrtl.uint<1>, !firrtl.rwprobe<colored<uint<8>, @DV>>, !firrtl.colored<uint<8>, @DV>
      }
    }
  }
}
