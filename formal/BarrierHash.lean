import BarrierBuffer

/-! Compute the barrier before requesting indices, the symbol digest
after reading the selected columns, and the final commitment from
the terminal coefficients. Equality to the checked call tape includes
all size and domain checks. -/
namespace BarrierHash
open FieldStream (Block Tape)
open QueryStream (Hash replay)
open BarrierStream (transition words symbols limit terminal step finish)
open BarrierBuffer (accept)
section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192

def ask (hash : Hash) (b : ByteArray) : Option Block :=
  if b.size < 2^64 then some (hash b) else none

def request (hash : Hash) (src first : Nat) (i : Fin 3)
    (old new : Block) (data : ByteArray) :=
  if src+3 < 2^32 ∧ first ≤ 31 ∧ data.size = words first i * 64 then
    ask hash (transition src first i old new data)
  else none

def respond (hash : Hash) (i : Fin 3) (n : Nat) (vs : ByteArray) :=
  if 0 < n ∧ n ≤ limit i ∧ vs.size = n*64 then
    ask hash (symbols i n vs)
  else none

def terminalHash (hash : Hash) (src : Nat) (old : Block) (data coeff : ByteArray) :=
  if src+3 < 2^32 ∧ data.size = 81*64 ∧ coeff.size = 64*64 then
    ask hash (terminal src old data coeff)
  else none

variable {src first n : Nat} {i : Fin 3} {old new root syms : Block}
    {data vs : ByteArray} {l : Tape} {hash : Hash}

theorem asked {b : ByteArray} :
    ask hash b = some root ↔ b.size < 2^64 ∧ root = hash b := by
  simp [ask,eq_comm]

private theorem gated {α : Type} {x : Option α} {y : α} {p : Prop} [Decidable p] :
    (if p then x else none) = some y ↔ p ∧ x = some y := by
  split <;> simp_all

theorem stage :
    accept hash (step src first i old new data n vs root syms) = some l ↔
      request hash src first i old new data = some root ∧
      respond hash i n vs = some syms ∧
      l = [(transition src first i old new data,root),(symbols i n vs,syms)] := by
  simp only [accept,Option.filter_eq_some_iff,step,request,respond,gated,asked,
    Option.some.injEq,QueryStream.played]
  constructor
  · rintro ⟨⟨h,rfl⟩,ok⟩
    simp at ok
    exact ⟨⟨⟨h.1,h.2.1,h.2.2.1⟩,ok.1⟩,⟨h.2.2.2,ok.2⟩,rfl⟩
  · rintro ⟨⟨⟨h,g,j⟩,v⟩,⟨k,w⟩,rfl⟩
    exact ⟨⟨⟨h,g,j,k⟩,rfl⟩,by simpa using And.intro v w⟩

theorem closed :
    accept hash (finish src old data vs root) = some l ↔
      terminalHash hash src old data vs = some root ∧ l = [(terminal src old data vs,root)] := by
  simp only [accept,Option.filter_eq_some_iff,finish,terminalHash,gated,asked,
    Option.some.injEq,QueryStream.played]
  constructor
  · rintro ⟨⟨h,rfl⟩,ok⟩
    exact ⟨⟨h,by simpa using ok⟩,rfl⟩
  · rintro ⟨⟨h,ok⟩,rfl⟩
    exact ⟨⟨h,rfl⟩,by simpa using ok⟩

end
end BarrierHash
