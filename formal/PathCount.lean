import PathStream

/-! A Q44 walk fixes its own shape. Compute its parent and sibling
counts before reading the proof, using only the sampled indices. -/
namespace PathCount
open FieldStream (Block Tape)
open PathStream (Nodes Children Siblings)
section
set_option maxHeartbeats 450000
set_option maxRecDepth 8192

def rest (i : Nat) (xs : List Nat) : List Nat :=
  if i%2 = 1 then xs else if xs.head? = some (i+1) then xs.tail else xs

theorem shorter (i : Nat) (xs : List Nat) : (rest i xs).length < (i::xs).length := by
  unfold rest
  split
  · simp
  · split <;> simp
    omega

def upper : List Nat → List Nat
  | [] => []
  | i::xs => i/2 :: upper (rest i xs)
termination_by xs => xs.length
decreasing_by exact shorter i xs

def parents : Nat → List Nat → Nat
  | 0, _ => 0
  | n+1, xs =>
    let ys := upper xs
    ys.length + parents n ys

def siblings (n : Nat) (xs : List Nat) := parents n xs + 1 - xs.length

variable {xs ys : Nodes} {todo more : Siblings} {c : Children} {l u : Tape} {n i : Nat}

theorem consumed {a : Block} (ok : PathStream.children i a xs todo = some c) :
    c.rest.map Prod.fst = rest i (xs.map Prod.fst) ∧
    xs.length + todo.length = c.rest.length + c.more.length + 1 := by
  by_cases odd : i%2 = 1
  · cases todo <;> simp [PathStream.children,rest,odd] at ok ⊢
    subst c
    simp [Nat.add_assoc]
  cases xs with
  | nil =>
    cases todo <;> simp [PathStream.children,rest,odd] at ok ⊢
    subst c
    simp
  | cons b tail =>
    obtain ⟨j,h⟩ := b
    by_cases twin : j = i+1
    · simp [PathStream.children,rest,odd,twin] at ok ⊢
      subst c
      simp
      omega
    · cases todo <;> simp [PathStream.children,rest,odd,twin] at ok ⊢
      subst c
      simp [Nat.add_assoc]

theorem layer (ok : PathStream.layer xs todo l = some (ys,more,u)) :
    ys.map Prod.fst = upper (xs.map Prod.fst) ∧
    l.length = u.length + ys.length ∧
    xs.length + todo.length = 2*ys.length + more.length := by
  induction l generalizing xs ys todo more u with
  | nil =>
    cases xs with
    | nil =>
      simp only [PathStream.layer,Option.some.injEq,Prod.mk.injEq] at ok
      obtain ⟨rfl,rfl,rfl⟩ := ok
      simp [upper]
    | cons => simp [PathStream.layer] at ok
  | cons t l ih =>
    cases xs with
    | nil =>
      simp only [PathStream.layer,Option.some.injEq,Prod.mk.injEq] at ok
      obtain ⟨rfl,rfl,rfl⟩ := ok
      simp [upper]
    | cons x xs =>
      obtain ⟨i,a⟩ := x
      obtain ⟨e,b⟩ := t
      obtain ⟨c,zs,res,v,pair,_,walk,eq⟩ := PathStream.consumed_pair ok
      obtain ⟨order,count⟩ := consumed pair
      obtain ⟨same,size,total⟩ := ih walk
      simp only [Prod.mk.injEq] at eq
      obtain ⟨rfl,rfl,rfl⟩ := eq
      rw [List.map_cons,List.map_cons,upper,same,order]
      simp only [List.length_cons]
      exact ⟨trivial,by omega,by omega⟩

theorem walk (ok : PathStream.walk n xs todo l = some ys) :
    l.length = parents n (xs.map Prod.fst) ∧
    todo.length + xs.length = l.length + ys.length := by
  induction n generalizing xs todo l with
  | zero =>
    cases todo <;> cases l <;> simp [PathStream.walk] at ok
    subst ys
    simp [parents]
  | succ n ih =>
    simp only [PathStream.walk,bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨zs,more,u⟩,step,last⟩ := ok
    obtain ⟨order,count,total⟩ := layer step
    obtain ⟨depth,used⟩ := ih last
    simp only at depth used
    simp only [parents,← order,List.length_map,← depth]
    exact ⟨by omega,by omega⟩

theorem exact_counts {raw : List Nat} {root : Block}
    (ok : PathStream.check n root raw xs todo l = some ()) :
    xs.length = (FoldStream.plan raw).length ∧
    l.length = parents n (FoldStream.plan raw) ∧
    todo.length = siblings n (FoldStream.plan raw) := by
  obtain ⟨_,order,run⟩ := PathStream.consumed ok
  obtain ⟨depth,used⟩ := walk run
  rw [← order,siblings,List.length_map,← depth]
  simp only [List.length_cons,List.length_nil] at used
  exact ⟨rfl,rfl,by omega⟩

end
end PathCount
