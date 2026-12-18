import IndexStream

/-! Chronological public product reader. The transmitted values are
compared in the order in which the verifier absorbs or squeezes them. -/
namespace ProductStream
open FieldStream (Block Tape sample)
section
set_option maxHeartbeats 450000
set_option maxRecDepth 8192

abbrev Result := Block × Nat × Tape

def data (tag label value : ByteArray) (prev : Block) (n : Nat) :=
  IndexStream.event prev (n+1) tag label value

def absorb (tag label value : ByteArray) (prev : Block) (n : Nat) : Tape → Option Result
  | [] => none
  | (x,h)::tail =>
    if n+1 < 2^64 ∧ x = data tag label value prev n then some (h,n+1,tail) else none

def draw (domain label value : ByteArray) (prev : Block) (n : Nat) (l : Tape) : Option Result := do
  let (b,next,j,tail) ← sample domain label prev n ByteArray.empty l
  if b = value then some (next,j,tail) else none

def rounds : List (ByteArray × ByteArray) → List ByteArray → Block → Nat → Tape → Option Result
  | [], [], prev, k, l => some (prev,k,l)
  | (a,b)::pairs, z::zs, prev, k, l => do
    let (h,i,r) ← absorb "data".toUTF8 "indexed-round".toUTF8 a prev k l
    let (w,j,s) ← absorb "data".toUTF8 "indexed-round".toUTF8 b h i r
    let (last,m,t) ← draw "sumcheck".toUTF8 "indexed-coordinate".toUTF8 z w j s
    rounds pairs zs last m t
  | _, _, _, _, _ => none

def check (q point : ByteArray) (pairs : List (ByteArray × ByteArray)) (zs : List ByteArray)
    (terminal : ByteArray) (prev : Block) (k : Nat) (l : Tape) : Option Result := do
  let (h,i,r) ← absorb "data".toUTF8 "indexed-polynomial".toUTF8 q prev k l
  let (w,j,s) ← draw "sumcheck".toUTF8 "indexed-point".toUTF8 point h i r
  let (last,m,t) ← rounds pairs zs w j s
  absorb "data".toUTF8 "indexed-terminal".toUTF8 terminal last m t

theorem absorbed {tag label value : ByteArray} {prev h : Block} {n i : Nat} {l t : Tape} :
    absorb tag label value prev n l = some (h,i,t) ↔
      n+1 < 2^64 ∧ i = n+1 ∧ l = (data tag label value prev n,h)::t := by
  match l with
  | [] => simp [absorb]
  | (x,w)::s =>
    rw [absorb]
    split <;> simp_all <;> grind

theorem drawn {domain label value : ByteArray} {prev h : Block} {n i : Nat} {l t : Tape} :
    draw domain label value prev n l = some (h,i,t) ↔
    sample domain label prev n ByteArray.empty l = some (value,h,i,t) := by
  unfold draw
  cases sample domain label prev n ByteArray.empty l with
  | none => simp
  | some r =>
    obtain ⟨b,w,j,s⟩ := r
    by_cases h : b = value <;> simp [h]

end
end ProductStream
