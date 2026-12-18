import PrefixStream

/-! Raw hash addresses for one public registered tile. Block values name
logged answers, including the five external request pins. -/
namespace PanelStream
open FieldStream (put Block Tape)
open PrefixStream (Request)
section
set_option maxHeartbeats 650000
set_option maxRecDepth 8192

structure Tile where
  registry : Block
  norms : Block
  replies : List Block
  slot : Fin (2^32)
  offset : Fin (2^32)
  root : Block
  raw : Block
  rows : Nat
  k : Nat
  low : Nat
  exponent : Fin (2^32)
  digits : Nat
  src : Nat
  first : Nat
  anchor : Block

structure Row where
  exponent : Fin (2^32)
  digits : Fin 256
  input : ByteArray
  hash : Block

structure Panel where
  group : Block
  context : Block
  frame : ByteArray
  claims : Block
  rows : List Row

def level (id depth height cols blowup count : Nat) :=
  put 4 id ++ put 1 depth ++ put 1 height ++ put 1 cols ++ put 1 blowup ++
    put 1 6 ++ put 2 count

def descriptor (d : Tile) :=
  d.root.val ++ d.raw.val ++ put 8 d.rows ++ put 8 d.k ++ put 4 d.low ++
    put 4 d.exponent.val ++ put 1 d.digits ++ put 1 4 ++
    level d.src 0 d.first 18 1 1500 ++ level (d.src+1) 1 4 14 2 1000 ++
    level (d.src+2) 2 4 10 2 1000 ++ level (d.src+3) 3 4 6 2 1000

def reply (d : Tile) (i : Nat) := d.replies[i/32]?.getD d.registry

def group (d : Tile) (i : Nat) :=
  "OBORO-llama31-linked-greedy-reply-group-v1".toUTF8 ++
    d.registry.val ++ (reply d i).val ++ put 4 (i%32)

def fields : Nat → List Row → ByteArray
  | _, [] => ByteArray.empty
  | i, r::rs => put 4 i ++ (put 4 r.exponent.val ++ (put 1 r.digits.val ++
      (r.hash.val ++ fields (i+1) rs)))

def context (d : Tile) (p : Panel) :=
  "OBORO-OBPR2-context".toUTF8 ++ d.registry.val ++ put 8 0 ++ p.group.val ++
    put 4 d.slot.val ++ put 4 d.offset.val ++ (d.anchor.val ++
      (put 4 p.rows.length ++ fields 0 p.rows))

def messages (d : Tile) (i : Nat) (p : Panel) : Tape :=
  (group d i,p.group)::(context d p,p.context)::(p.frame,p.claims)::
    p.rows.map fun r => (r.input,r.hash)

def calls (d : Tile) : Nat → List Panel → Tape
  | _, [] => []
  | i, p::ps => messages d i p ++ calls d (i+1) ps

def inputs (d : Tile) (ps : List Panel) : Tape :=
  (descriptor d,d.anchor)::calls d 0 ps

def tail (x : ByteArray) := x.extract (x.size-64) x.size

def links : List Request → List Panel → Bool
  | [], [] => true
  | (x,y,n)::rs, p::ps => decide (n = p.rows.length ∧ tail x = p.context.val ∧
      tail y = p.claims.val) && links rs ps
  | _, _ => false

def enrollment (d : Tile) : Tape → Bool
  | _::_::(_,w)::(x,v)::(y,_)::_ =>
    decide (x = IndexStream.event w 3 "phase1".toUTF8 "registered-digit-codeword".toUTF8 d.root.val ∧
      y = IndexStream.event v 4 "data".toUTF8 "norm-catalog".toUTF8 d.norms.val)
  | _ => false

def check (d : Tile) (ps : List Panel) (all : Tape) : Option PrefixStream.Result := do
  let (rs,h,t) ← PrefixStream.read all
  guard (d.replies.length = 5 && enrollment d all && links rs ps)
  return (rs,h,t)

theorem checked {d : Tile} {ps : List Panel} {all t : Tape} {rs : List Request} {h : Block}
    (ok : check d ps all = some (rs,h,t)) :
    PrefixStream.read all = some (rs,h,t) ∧ d.replies.length = 5 ∧
    enrollment d all = true ∧ links rs ps = true := by
  unfold check at ok
  cases eq : PrefixStream.read all with
  | none => simp [eq] at ok
  | some arg =>
    obtain ⟨es,v,l⟩ := arg
    by_cases cond : d.replies.length = 5 ∧ enrollment d all = true ∧ links es ps = true
    · simp [eq,cond.1,cond.2.1,cond.2.2,guard] at ok
      obtain ⟨rfl,rfl,rfl⟩ := ok
      exact ⟨rfl,cond⟩
    · simp only [eq,Option.bind_eq_bind,Option.bind] at ok
      simp [guard,and_assoc,cond] at ok

theorem attached {d : Tile} {l : Tape} (ok : enrollment d l = true) :
    ∃ a b c w v z rest, l = a::b::(c,w)::
      (IndexStream.event w 3 "phase1".toUTF8 "registered-digit-codeword".toUTF8 d.root.val,v)::
      (IndexStream.event v 4 "data".toUTF8 "norm-catalog".toUTF8 d.norms.val,z)::rest := by
  match l with
  | a::b::(c,w)::(x,v)::(y,z)::rest =>
    rw [enrollment] at ok
    obtain ⟨rfl,rfl⟩ := of_decide_eq_true ok
    exact ⟨a,b,c,w,v,z,rest,rfl⟩
  | [] | [_] | [_,_] | [_,_,_] | [_,_,_,_] => contradiction

end
end PanelStream
