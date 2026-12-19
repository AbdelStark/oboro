import FieldHash

/-! A reader checks one requested value. A producer constructs the
value and just the calls for it. Composition charges the first log
before the second operation starts. -/
namespace CallPair
open FieldStream (Block Tape)
open ProductStream (Result)
open QueryStream (Hash replay)
section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192

variable {α β γ : Type} {hash : Hash}

abbrev Source (α : Type) := Nat → Block → Nat → Option (α × Result)
abbrev Reader := Block → Nat → Tape → Option Result

structure Agrees (hash : Hash) (source : Source α) (a : α) (read : Reader) : Prop where
  generated : ∀ {fuel prev n last k log}, source fuel prev n = some (a,last,k,log) →
    log.length ≤ fuel ∧ n+log.length = k ∧ replay hash log = true ∧
    ∀ suffix, read prev n (log++suffix) = some (last,k,suffix)
  monotone : ∀ {prev n log last k tail}, read prev n log = some (last,k,tail) → n ≤ k
  recovered : ∀ {fuel prev n log last k tail}, read prev n log = some (last,k,tail) →
    replay hash log = true → k ≤ n+fuel →
    ∃ t, log = t ++ tail ∧ source fuel prev n = some (a,last,k,t)

def chain (r s : Reader) : Reader := fun h n l => do
  let (v,i,t) ← r h n l
  s v i t

def pair (op : α → β → γ) (p : Source α) (q : Source β) : Source γ :=
  fun fuel h n => do
    let (a,v,i,t) ← p fuel h n
    let (b,w,j,u) ← q (fuel-t.length) v i
    return (op a b,w,j,t++u)

theorem linked {p : Source α} {q : Source β} {r s : Reader} {a : α} {b : β}
    (left : Agrees hash p a r) (right : Agrees hash q b s)
    (op : α → β → γ) (sep : ∀ x y, op x y = op a b → x = a ∧ y = b) :
    Agrees hash (pair op p q) (op a b) (chain r s) where
  generated := by
    intro fuel prev n last k log ok
    simp only [pair,bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨x,v,i,t⟩,first,⟨y,w,j,u⟩,second,eq⟩ := ok
    simp only [pure,Option.some.injEq,Prod.mk.injEq] at eq
    dsimp only at second
    obtain ⟨aa,bb⟩ := sep x y eq.1
    obtain ⟨_,rfl,rfl,rfl⟩ := eq
    subst x y
    obtain ⟨cap,steps,seen,read⟩ := left.generated first
    obtain ⟨room,count,played,more⟩ := right.generated second
    simp only [List.length_append,QueryStream.appended,seen,played,Bool.true_and]
    refine ⟨by omega,by omega,trivial,?_⟩
    intro suffix
    rw [List.append_assoc]
    simp [chain,read,more]
  monotone := by
    intro prev n log last k tail ok
    simp only [chain,bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨v,i,t⟩,first,second⟩ := ok
    exact Nat.le_trans (left.monotone first) (right.monotone second)
  recovered := by
    intro fuel prev n log last k tail ok seen room
    simp only [chain,bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨v,i,t⟩,first,second⟩ := ok
    change s v i t = _ at second
    obtain ⟨u,rfl,built⟩ := left.recovered first seen (Nat.le_trans (right.monotone second) room)
    obtain ⟨cap,count,_,_⟩ := left.generated built
    rw [QueryStream.appended,Bool.and_eq_true] at seen
    obtain ⟨w,rfl,done⟩ := right.recovered (fuel := fuel-u.length) second seen.2 (by omega)
    exact ⟨u++w,(List.append_assoc ..).symm,by simp [pair,built,done]⟩

def send (hash : Hash) (tag label value : ByteArray) : Source Unit :=
  fun fuel prev n =>
    let x := ProductStream.data tag label value prev n
    if 0 < fuel ∧ n+1 < 2^64 ∧ x.size < 2^64 then
      let h := hash x
      some ((),h,n+1,[(x,h)])
    else none

theorem sent (hash : Hash) (tag label value : ByteArray) :
    Agrees hash (send hash tag label value) () (ProductStream.absorb tag label value) where
  generated := by
    intro fuel prev n last k log ok
    simp only [send] at ok
    split at ok
    · rename_i h
      cases ok
      refine ⟨h.1,rfl,by simp [replay,h.2.2],?_⟩
      intro suffix
      exact ProductStream.absorbed.mpr ⟨h.2.1,rfl,rfl⟩
    · contradiction
  monotone := by
    intro prev n log last k tail ok
    obtain ⟨_,rfl,_⟩ := ProductStream.absorbed.mp ok
    exact Nat.le_succ _
  recovered := by
    intro fuel prev n log last k tail ok seen room
    obtain ⟨count,rfl,rfl⟩ := ProductStream.absorbed.mp ok
    obtain ⟨size,eq⟩ := QueryStream.played.mp seen _ List.mem_cons_self
    have cap : 0 < fuel := by omega
    dsimp only at size eq
    subst last
    exact ⟨[_],rfl,by simp [send,cap,count,size]⟩

def take (hash : Hash) (domain label : ByteArray) : Source ByteArray :=
  fun fuel h n => FieldHash.draw hash domain label fuel h n .empty

theorem taken (hash : Hash) (domain label x : ByteArray) :
    Agrees hash (take hash domain label) x (ProductStream.draw domain label x) where
  generated := by
    intro fuel prev n last k log ok
    obtain ⟨_,cap,count,_,seen,read⟩ := FieldHash.generated ok
    exact ⟨cap,count,seen,fun suffix => ProductStream.drawn.mpr (read suffix)⟩
  monotone := fun ok => Nat.le_of_lt (FieldHash.later (ProductStream.drawn.mp ok))
  recovered := fun ok => FieldHash.recovered (ProductStream.drawn.mp ok)

def before (p : Source Unit) (q : Source α) : Source α := pair (fun _ a => a) p q

def after (p : Source α) (q : Source Unit) : Source α := pair (fun a _ => a) p q

theorem leading {p : Source Unit} {q : Source α} {r s : Reader} {a : α}
    (left : Agrees hash p () r) (right : Agrees hash q a s) :
    Agrees hash (before p q) a (chain r s) :=
  linked left right (fun _ x => x) fun _ _ h => ⟨rfl,h⟩

theorem trailing {p : Source α} {q : Source Unit} {r s : Reader} {a : α}
    (left : Agrees hash p a r) (right : Agrees hash q () s) :
    Agrees hash (after p q) a (chain r s) :=
  linked left right (fun x _ => x) fun _ _ h => ⟨h,rfl⟩

def nil (a : α) : Source α := fun _ h n => some (a,h,n,[])

theorem empty (hash : Hash) (a : α) :
    Agrees hash (nil a) a (fun h n l => some (h,n,l)) where
  generated := by
    intro fuel prev n last k log ok
    cases ok
    simp [replay]
  monotone := by
    intro prev n log last k tail ok
    cases ok
    exact Nat.le_refl _
  recovered := by
    intro fuel prev n log last k tail ok _ _
    cases ok
    exact ⟨[],rfl,rfl⟩

end
end CallPair
