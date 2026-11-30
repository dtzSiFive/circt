// RUN: circt-opt %s --allow-unregistered-dialect --split-input-file --pass-pipeline='builtin.module(firrtl.circuit(test-inner-ref-users))' -o /dev/null 2>&1 | FileCheck %s

// Holders: the circuit's own annotations, hierpaths, an rwprobe, a verbatim
// expression, a module annotation and an unregistered op.  Only the hierpaths
// and the rwprobe implement InnerRefUserOpInterface.

// CHECK:      inner refs: 7, users: 8
// CHECK-NEXT: #hw.innerNameRef<@Child::@w> -> firrtl.wire
// CHECK-NEXT:   firrtl.circuit "Top"
// CHECK-NEXT:   hw.hierpath @nla
// CHECK-NEXT:   firrtl.ref.rwprobe
// CHECK-NEXT: #hw.innerNameRef<@Child::@y> -> firrtl.wire field 2
// CHECK-NEXT:   firrtl.circuit "Top"
// CHECK-NEXT: #hw.innerNameRef<@Child::@out> -> port 0
// CHECK-NEXT:   hw.hierpath @nlaPort
// CHECK-NEXT: #hw.innerNameRef<@Child::@x> -> firrtl.wire field 1
// CHECK-NEXT:   hw.hierpath @nlaField
// CHECK-NEXT:   firrtl.module @Top
// CHECK-NEXT: #hw.innerNameRef<@Child::@nope> -> dangling
// CHECK-NEXT:   unknown.op
// CHECK-NEXT: #hw.innerNameRef<@Missing::@a> -> dangling
// CHECK-NEXT:   unknown.op
// CHECK-NEXT: #hw.innerNameRef<@Top::@child> -> firrtl.instance
// CHECK-NEXT:   hw.hierpath @nla
// CHECK-NEXT:   hw.hierpath @nlaPort
// CHECK-NEXT:   hw.hierpath @nlaField
// CHECK-NEXT:   firrtl.verbatim.expr
// CHECK-NOT:  #hw.innerNameRef
firrtl.circuit "Top" attributes {annotations = [
  {class = "circuit", key = #hw.innerNameRef<@Child::@w>,
   nested = {array = [#hw.innerNameRef<@Child::@y>]}}
]} {
  hw.hierpath private @nla [@Top::@child, @Child::@w]
  hw.hierpath private @nlaPort [@Top::@child, @Child::@out]
  hw.hierpath private @nlaField [@Top::@child, @Child::@x]
  firrtl.module @Top() attributes {annotations = [
    {class = "module", target = #hw.innerNameRef<@Child::@x>}
  ]} {
    %out = firrtl.instance child sym @child @Child(out out: !firrtl.uint<1>)
    %v = firrtl.verbatim.expr "{{0}}" : () -> !firrtl.uint<1> {symbols = [#hw.innerNameRef<@Top::@child>]}
  }
  firrtl.module @Child(out %out: !firrtl.uint<1> sym @out) {
    %w = firrtl.wire sym @w : !firrtl.uint<1>
    %x = firrtl.wire sym [<@x,1,public>, <@y,2,public>] : !firrtl.vector<uint<1>,2>
    %rw = firrtl.ref.rwprobe <@Child::@w> : !firrtl.rwprobe<uint<1>>
    "unknown.op"() {refs = [#hw.innerNameRef<@Child::@nope>, #hw.innerNameRef<@Missing::@a>]} : () -> ()
    firrtl.matchingconnect %out, %w : !firrtl.uint<1>
  }
}

// -----

// A circuit without inner references.

// CHECK: inner refs: 0, users: 0
// CHECK-NOT: #hw.innerNameRef
firrtl.circuit "Empty" {
  firrtl.module @Empty() {
    %w = firrtl.wire sym @w : !firrtl.uint<1>
  }
}
