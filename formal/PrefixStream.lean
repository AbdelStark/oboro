import IndexStream

/-! Indexed public transcript initialization and the first 330 calls.
The root, norm, context and claim digests require separate preimage records. -/
namespace PrefixStream
open FieldStream (put part Tape Block)
section
set_option maxHeartbeats 650000
set_option maxRecDepth 8192

def initial :=
  "OBORO-TRANSCRIPT512-V2:".toUTF8 ++ part "OBORO-public-bf16-indexed-diagonals-v1".toUTF8

inductive Op where
  | header | arithmetic | root | norms | replies | cohorts | context | claims

def Op.tag : Op → String
  | .header => "header"
  | .root => "phase1"
  | _ => "data"

def Op.label : Op → String
  | .header => ""
  | .arithmetic => "public-arithmetic"
  | .root => "registered-digit-codeword"
  | .norms => "norm-catalog"
  | .replies => "session-replies"
  | .cohorts => "reply-cohorts"
  | .context => "joint-context"
  | .claims => "joint-claims"

def Op.expected : Op → Option ByteArray
  | .header => some ("OBRO".toUTF8 ++ put 4 0x00020201 ++ put 8 0)
  | .arithmetic => some (put 1 4)
  | .replies => some (put 8 5)
  | .cohorts => some (put 8 32)
  | _ => none

inductive Item where
  | single (op : Op)
  | pair (count : Nat)

def reply := Item.single .cohorts :: (List.replicate 31 (.pair 32) ++ [.pair 31])

def schedule : List Item :=
  [.single .header,.single .arithmetic,.single .root,.single .norms,.single .replies] ++
    (List.replicate 5 reply).flatten

def accepts (op : Op) (prev : Block) (n : Nat) (x : ByteArray) :=
  let word := x.extract (x.size-64) x.size
  decide (n+1 < 2^64 ∧ (op.expected.isSome ∨ word.size = 64) ∧
    x = IndexStream.event prev (n+1) op.tag.toUTF8 op.label.toUTF8 (op.expected.getD word))

abbrev Request := ByteArray × ByteArray × Nat
abbrev Result := List Request × Block × Tape

def parse : List Item → Block → Nat → Tape → Option Result
  | [], h, _, l => some ([],h,l)
  | .single op :: rest, h, n, (x,v)::l =>
    if accepts op h n x then parse rest v (n+1) l else none
  | .pair count :: rest, h, n, (x,v)::(y,w)::l =>
    if accepts .context h n x && accepts .claims v (n+1) y then do
      let (reqs,last,t) ← parse rest w (n+2) l
      return ((x,y,count)::reqs,last,t)
    else none
  | _,_,_,_ => none

def read : Tape → Option Result
  | (x,v)::l => if x = initial then parse schedule v 0 l else none
  | [] => none

theorem start {l t : Tape} {h : Block} {rs : List Request} (ok : read l = some (rs,h,t)) :
    ∃ v s, l = (initial,v)::s ∧ parse schedule v 0 s = some (rs,h,t) := by
  match l with
  | [] => contradiction
  | (x,v)::s =>
    rw [read] at ok
    split at ok
    · subst x; exact ⟨v,s,rfl,ok⟩
    · contradiction

end
end PrefixStream
