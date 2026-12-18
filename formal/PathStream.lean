import FoldStream

/-! Check a bottom-up Q44 walk against the exact parent hash calls in
order. A missing child consumes one sibling from the transport. -/
namespace PathStream
open FieldStream (Block Tape put)
section
set_option maxHeartbeats 450000
set_option maxRecDepth 8192

abbrev Nodes := List (Nat × Block)
abbrev Siblings := List Block
abbrev State := Nodes × Siblings × Tape

structure Children where
  left : Block
  right : Block
  rest : Nodes
  more : Siblings

def children (i : Nat) (a : Block) (xs : Nodes) (todo : Siblings) : Option Children :=
  if i%2 = 1 then
    todo.head?.map fun b => ⟨b,a,xs,todo.tail⟩
  else if xs.head?.map Prod.fst = some (i+1) then
    xs.head?.map fun b => ⟨a,b.2,xs.tail,todo⟩
  else
    todo.head?.map fun b => ⟨a,b,xs,todo.tail⟩

def parent (left right : Block) : ByteArray := put 1 1 ++ left.val ++ right.val

def layer : Nodes → Siblings → Tape → Option State
  | [], todo, l => some ([],todo,l)
  | _::_, _, [] => none
  | (i,a)::xs, todo, (input,t)::l => do
    let c ← children i a xs todo
    guard (input = parent c.left c.right)
    let (ys,more,u) ← layer c.rest c.more l
    return ((i/2,t)::ys,more,u)

def walk : Nat → Nodes → Siblings → Tape → Option Nodes
  | 0, xs, [], [] => some xs
  | 0, _, _, _ => none
  | n+1, xs, todo, l => do
    let (ys,more,u) ← layer xs todo l
    walk n ys more u

def check (n : Nat) (root : Block) (raw : List Nat) (xs : Nodes)
    (todo : Siblings) (l : Tape) : Option Unit := do
  guard (0 < n ∧ n ≤ 30 ∧ raw ≠ [] ∧ raw.all (· < 2^n))
  guard (xs.map Prod.fst = FoldStream.plan raw)
  let last ← walk n xs todo l
  guard (last = [(0,root)])

theorem consumed {n : Nat} {root : Block} {raw : List Nat} {xs : Nodes}
    {todo : Siblings} {l : Tape} (ok : check n root raw xs todo l = some ()) :
    (0 < n ∧ n ≤ 30 ∧ raw ≠ [] ∧ ∀ i ∈ raw, i < 2^n) ∧
      xs.map Prod.fst = FoldStream.plan raw ∧ walk n xs todo l = some [(0,root)] := by
  simp only [check,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨⟩,valid,⟨⟩,order,last,h,done⟩ := ok
  simp [guard] at valid order done
  exact ⟨valid,order,done ▸ h⟩

theorem consumed_pair {i : Nat} {a t : Block} {xs : Nodes} {todo : Siblings}
    {input : ByteArray} {l : Tape} {res : State}
    (ok : layer ((i,a)::xs) todo ((input,t)::l) = some res) :
    ∃ c ys more u, children i a xs todo = some c ∧ input = parent c.left c.right ∧
      layer c.rest c.more l = some (ys,more,u) ∧ res = ((i/2,t)::ys,more,u) := by
  simp only [layer,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨c,step,⟨⟩,eq,⟨ys,more,u⟩,rest,done⟩ := ok
  simp [guard] at eq
  exact ⟨c,ys,more,u,step,eq,rest,(Option.some.inj done).symm⟩

end
end PathStream
