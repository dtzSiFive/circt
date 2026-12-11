// RUN: circt-opt %s --pass-pipeline='builtin.module(firrtl-link-circuits{base-circuit=A mangle-colliding-only=true})' --split-input-file | FileCheck %s
// RUN: circt-opt %s --pass-pipeline='builtin.module(firrtl-link-circuits{base-circuit=A})' --split-input-file | FileCheck %s --check-prefix=ALL

// Only private symbols whose names collide are renamed.
// CHECK-LABEL: firrtl.circuit "A"
// CHECK:         firrtl.module private @Unique()
// CHECK:         firrtl.module private @A_Helper()
// CHECK:         firrtl.module @A()
// CHECK-NEXT:      firrtl.instance unique @Unique()
// CHECK-NEXT:      firrtl.instance helper @A_Helper()
// CHECK:         firrtl.module private @B_Helper()
// CHECK:         firrtl.module @B()
// CHECK-NEXT:      firrtl.instance helper @B_Helper()
// ALL-LABEL: firrtl.circuit "A"
// ALL:         firrtl.module private @A_Unique()
// ALL:         firrtl.module private @A_Helper()
// ALL:         firrtl.module private @B_Helper()
module {
  firrtl.circuit "A" {
    firrtl.module private @Unique() {}
    firrtl.module private @Helper() {}
    firrtl.module @A() {
      firrtl.instance unique @Unique()
      firrtl.instance helper @Helper()
    }
  }
  firrtl.circuit "B" {
    firrtl.module private @Helper() {}
    firrtl.module @B() {
      firrtl.instance helper @Helper()
    }
  }
}

// -----

// A renamed class is renamed inside every type that names it.
// CHECK-LABEL: firrtl.circuit "A"
// CHECK:         firrtl.class private @A_Info(out %x: !firrtl.integer)
// CHECK:         firrtl.class private @A_Holder(out %infos: !firrtl.list<class<@A_Info(out x: !firrtl.integer)>>)
// CHECK-NEXT:      %info = firrtl.object @A_Info(out x: !firrtl.integer)
// CHECK-NEXT:      %0 = firrtl.list.create %info : !firrtl.list<class<@A_Info(out x: !firrtl.integer)>>
// CHECK:         firrtl.module @A(out %holder: !firrtl.class<@A_Holder(out infos: !firrtl.list<class<@A_Info(out x: !firrtl.integer)>>)>)
// CHECK:         firrtl.class private @B_Info()
module {
  firrtl.circuit "A" {
    firrtl.class private @Info(out %x: !firrtl.integer) {
      %0 = firrtl.integer 1
      firrtl.propassign %x, %0 : !firrtl.integer
    }
    firrtl.class private @Holder(out %infos: !firrtl.list<class<@Info(out x: !firrtl.integer)>>) {
      %info = firrtl.object @Info(out x: !firrtl.integer)
      %0 = firrtl.list.create %info : !firrtl.list<class<@Info(out x: !firrtl.integer)>>
      firrtl.propassign %infos, %0 : !firrtl.list<class<@Info(out x: !firrtl.integer)>>
    }
    firrtl.module @A(out %holder: !firrtl.class<@Holder(out infos: !firrtl.list<class<@Info(out x: !firrtl.integer)>>)>) {
      %h = firrtl.object @Holder(out infos: !firrtl.list<class<@Info(out x: !firrtl.integer)>>)
      firrtl.propassign %holder, %h : !firrtl.class<@Holder(out infos: !firrtl.list<class<@Info(out x: !firrtl.integer)>>)>
    }
  }
  firrtl.circuit "B" {
    firrtl.class private @Info() {}
    firrtl.class private @Holder() {}
    firrtl.module @B() {}
  }
}

// -----

// Extmodules that differ only in parameters are distinct blackboxes.
// The later one is renamed; its defname is unchanged.
// Equivalent extmodules merge, keeping the annotations of both.
// CHECK-LABEL: firrtl.circuit "A"
// CHECK:         firrtl.extmodule private @Reader<FORMAT: none = "a=%d">
// CHECK-SAME:      annotations = [{class = "a"}, {class = "b"}]
// CHECK-SAME:      defname = "plusarg_reader"
// CHECK:         firrtl.module @A()
// CHECK-NEXT:      firrtl.instance r @Reader()
// CHECK:         firrtl.extmodule private @B_Reader<FORMAT: none = "b=%d">
// CHECK-SAME:      defname = "plusarg_reader"
// CHECK:         firrtl.module @B()
// CHECK-NEXT:      firrtl.instance r @B_Reader()
// CHECK-NOT:     firrtl.extmodule
// CHECK:         firrtl.module @C()
// CHECK-NEXT:      firrtl.instance r @Reader()
module {
  firrtl.circuit "A" {
    firrtl.extmodule private @Reader<FORMAT: none = "a=%d">() attributes {annotations = [{class = "a"}], defname = "plusarg_reader"}
    firrtl.module @A() {
      firrtl.instance r @Reader()
    }
  }
  firrtl.circuit "B" {
    firrtl.extmodule private @Reader<FORMAT: none = "b=%d">() attributes {defname = "plusarg_reader"}
    firrtl.module @B() {
      firrtl.instance r @Reader()
    }
  }
  firrtl.circuit "C" {
    firrtl.extmodule private @Reader<FORMAT: none = "a=%d">() attributes {annotations = [{class = "a"}, {class = "b"}], defname = "plusarg_reader"}
    firrtl.module @C() {
      firrtl.instance r @Reader()
    }
  }
}
