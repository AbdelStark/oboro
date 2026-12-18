import ReachableColumns

/-! The Q44 bottom-up sibling walk supplies a path for every queried leaf.
Layer inputs are sorted, deduplicated and paired exactly on adjacent siblings. -/

namespace Q44Paths
open FieldPrefix HashDependencies ReachableColumns

abbrev Node := Nat × Digest
abbrev Nodes := List Node
abbrev Siblings := List Digest

variable {X S : Type}
variable (wire : X → List Bool) (d : List (Record X Digest))

def Hashed (a b t : Digest) :=
  ∃ x, (x,t) ∈ d ∧ wire x = parent a b

/-- Each branch consumes exactly one or two resident child digests.
A missing child additionally consumes the next digest in the bundle. -/
inductive Layer : Nodes → Siblings → Nodes → Siblings → Prop where
  | nil : Layer [] more [] more
  | both : Hashed wire d a b t → Layer xs todo ys more →
      Layer ((2*i,a)::(2*i+1,b)::xs) todo ((i,t)::ys) more
  | left : xs.head?.map Prod.fst ≠ some (2*i+1) →
      Hashed wire d a b t → Layer xs todo ys more →
      Layer ((2*i,a)::xs) (b::todo) ((i,t)::ys) more
  | right : Hashed wire d a b t → Layer xs todo ys more →
      Layer ((2*i+1,b)::xs) (a::todo) ((i,t)::ys) more

inductive Walk : Nat → Nodes → Siblings → Nodes → Prop where
  | zero : Walk 0 xs [] xs
  | succ : Layer wire d xs todo ys more → Walk n ys more zs →
      Walk (n+1) xs todo zs

-- Strict ascending order from the smallest permitted index.
inductive Ordered : Nat → Nodes → Prop where
  | nil : Ordered lo []
  | cons : lo ≤ i → Ordered (i+1) xs → Ordered lo ((i,h)::xs)

variable {wire d} {xs ys zs : Nodes} {todo more : Siblings}
    {start i n : Nat} {h : Digest}

private theorem skip (ok : Ordered (2*i+1) xs) (miss : xs.head?.map Prod.fst ≠ some (2*i+1)) :
    Ordered (2*i+2) xs := by
  cases ok with
  | nil => exact .nil
  | @cons _ j _ _ le ord =>
    have diff : j ≠ 2*i+1 := fun eq => miss (by rw [eq]; rfl)
    exact .cons (by omega) ord

theorem ordered (level : Layer wire d xs todo ys more) (ok : Ordered (2*start) xs) :
    Ordered start ys := by
  induction level generalizing start with
  | nil => exact .nil
  | @both _ _ _ _ _ _ _ i _ _ ih =>
    cases ok with
    | cons h rest =>
      cases rest with
      | cons _ last =>
        exact .cons (by omega) (ih (start := i+1) (by rwa [Nat.mul_add,Nat.mul_one]))
  | @left i _ _ _ _ _ _ _ miss _ _ ih =>
    cases ok with
    | cons h rest =>
      exact .cons (by omega) (ih (start := i+1)
        (by rw [Nat.mul_add,Nat.mul_one]; exact skip rest miss))
  | @right _ _ _ _ _ _ _ i _ _ ih =>
    cases ok with
    | cons h rest =>
      exact .cons (by omega) (ih (start := i+1) (by rwa [Nat.mul_add,Nat.mul_one]))

theorem in_range (level : Layer wire d xs todo ys more) (ok : ∀ a ∈ xs, a.1 < 2^(n+1)) :
    ∀ a ∈ ys, a.1 < 2^n := by
  rw [Nat.pow_succ] at ok
  induction level with
  | nil => simp
  | both _ _ ih | left _ _ _ ih | right _ _ ih =>
    simp only [List.forall_mem_cons] at ok ⊢
    exact ⟨by omega, ih (by first | exact ok.2 | exact ok.2.2)⟩

private theorem each (level : Layer wire d xs todo ys more) (mem : (i,h) ∈ xs) :
    ∃ a b t, (i/2,t) ∈ ys ∧ Hashed wire d a b t ∧ (if i%2 = 1 then b else a) = h := by
  induction level with
  | nil => contradiction
  | both pair _ ih =>
    rcases List.mem_cons.mp mem with e|tail
    · obtain ⟨rfl,rfl⟩ := Prod.mk.inj e
      exact ⟨_,_,_, List.mem_cons.mpr (.inl (Prod.ext (by dsimp; omega) rfl)),pair,
        by split <;> first | rfl | omega⟩
    rcases List.mem_cons.mp tail with e|tail
    · obtain ⟨rfl,rfl⟩ := Prod.mk.inj e
      exact ⟨_,_,_, List.mem_cons.mpr (.inl (Prod.ext (by dsimp; omega) rfl)),pair,
        by split <;> first | rfl | omega⟩
    obtain ⟨a,b,t,ht,hp,eq⟩ := ih tail
    exact ⟨a,b,t,List.mem_cons.mpr (.inr ht),hp,eq⟩
  | left _ pair _ ih | right pair _ ih =>
    rcases List.mem_cons.mp mem with e|tail
    · obtain ⟨rfl,rfl⟩ := Prod.mk.inj e
      exact ⟨_,_,_, List.mem_cons.mpr (.inl (Prod.ext (by dsimp; omega) rfl)),pair,
        by split <;> first | rfl | omega⟩
    obtain ⟨a,b,t,ht,hp,eq⟩ := ih tail
    exact ⟨a,b,t,List.mem_cons.mpr (.inr ht),hp,eq⟩

theorem unique_root (walk : Walk wire d n xs todo ys)
    (ok : Ordered 0 xs) (bound : ∀ a ∈ xs, a.1 < 2^n)
    (root : ys.head?.map Prod.snd = some h) : ys = [(0,h)] := by
  induction walk with
  | zero =>
    cases ok with
    | nil => contradiction
    | @cons _ j _ _ le rest =>
      simp only [List.head?_cons, Option.map_some, Option.some.injEq] at root
      simp only [List.forall_mem_cons, Nat.pow_zero] at bound
      cases rest with
      | nil =>
        have : j = 0 := by omega
        rw [this,root]
      | cons =>
        simp only [List.forall_mem_cons] at bound
        omega
  | succ level _ ih => exact ih (ordered level ok) (in_range level bound) root

-- The next bit of the index is prepended to the path already reconstructed.
def turn (i : Nat) := decide (i%2 = 1)
def climb : Nat → Nat → List Bool → List Bool
  | 0, _, prev => prev
  | n+1, i, prev => climb n (i/2) (turn i :: prev)

def directions (i n : Nat) := (List.range n).reverse.map (fun k => turn (i / 2^k))

theorem order (n i : Nat) (prev : List Bool) :
    climb n i prev = directions i n ++ prev := by
  induction n generalizing i prev with
  | zero => rfl
  | succ n ih =>
    rw [climb, ih]
    have shift : (List.range (n+1)) = 0 :: (List.range n).map Nat.succ :=
      List.range_succ_eq_map
    simp only [directions, shift, List.reverse_cons, ← List.map_reverse, List.map_append,
      List.map_map, List.map_cons,List.map_nil, Function.comp_def, Nat.pow_zero,
      Nat.div_one, Nat.div_div_eq_div_mul, Nat.pow_succ',List.append_assoc,List.cons_append,
      List.nil_append]

theorem lift {leaf : X → Option S} {prev : List Bool} {v : S}
    (walk : Walk wire d n xs todo ys) (mem : (i,h) ∈ xs)
    (seen : Opened wire leaf d prev h v) :
    ∃ node ∈ ys, Opened wire leaf d (climb n i prev) node.2 v := by
  induction walk generalizing i h prev with
  | zero => exact ⟨_,mem,seen⟩
  | succ level _ ih =>
    obtain ⟨l,r,t,ht,⟨x,record,pair⟩,eq⟩ := each level mem
    rw [climb]
    apply ih ht
    apply Opened.branch record pair
    simpa only [turn,decide_eq_true_eq,eq] using seen

/-- Only the first remaining digest is compared to the trusted root.
Sortedness and the index range force it to be the unique survivor. -/
theorem individual {leaf : X → Option S} {v : S} {root : Digest}
    (walk : Walk wire d n xs todo ys)
    (ok : Ordered 0 xs) (bound : ∀ a ∈ xs, a.1 < 2^n)
    (check : ys.head?.map Prod.snd = some root)
    (mem : (i,h) ∈ xs) (seen : Opened wire leaf d [] h v) :
    Opened wire leaf d (directions i n) root v := by
  obtain ⟨node,nodeMem,proof⟩ := lift walk mem seen
  rw [unique_root walk ok bound check, List.mem_singleton] at nodeMem
  simpa only [nodeMem,order,List.append_nil] using proof

/-- Sorted, deduplicated indices may represent any order of queries including
duplicates. Only membership matters for covering every requested index. -/
theorem authenticated (s : Layout X Digest) (leaf : Nat → X → Option S) (value : Nat → S)
    {queries : List Nat} {root : Digest}
    (indices : ∀ j, j ∈ queries ↔ j ∈ xs.map Prod.fst)
    (ok : Ordered 0 xs) (bound : ∀ a ∈ xs, a.1 < 2^n)
    (opened : ∀ j v, (j,v) ∈ xs → Opened wire (leaf j) d [] v (value j))
    (walk : Walk wire d n xs todo ys)
    (check : ys.head?.map Prod.snd = some root) (query : i ∈ queries) :
    Runs s d (path wire (leaf i) (directions i n) root) (value i) := by
  obtain ⟨⟨j,v⟩,mem,eq⟩ := List.mem_map.mp ((indices i).mp query)
  change j = i at eq
  subst j
  exact decode_path s wire (leaf i) (individual walk ok bound check mem (opened i v mem))

theorem lengths (level : Layer wire d xs todo ys more) :
    ys.length ≤ xs.length ∧ xs.length + todo.length = 2*ys.length + more.length := by
  induction level <;> simp <;> omega

private theorem keep_missing {l r : Nodes} (absent : (l ++ r).head?.map Prod.fst ≠ some i) :
    l.head?.map Prod.fst ≠ some i := by
  cases l
  · simp
  · exact absent

/-- Chunking the compression calls does not change the ordered pairs.
After any number of parent writes all overwritten slots were already read. -/
theorem cut (level : Layer wire d xs todo ys more) (m : Nat) :
    ∃ left right unused, xs = left ++ right ∧
      Layer wire d left todo (ys.take m) unused ∧ Layer wire d right unused (ys.drop m) more := by
  induction level generalizing m with
  | nil => exact ⟨[],[],_,rfl, by rw [List.take_nil]; exact .nil, by rw [List.drop_nil]; exact .nil⟩
  | both pair tail ih =>
    cases m with
    | zero => exact ⟨[],_,_,rfl,.nil,.both pair tail⟩
    | succ m =>
      obtain ⟨l,r,s,h,a,b⟩ := ih m
      subst_vars
      exact ⟨_::_::l,r,s,rfl,.both pair a,b⟩
  | left miss pair tail ih =>
    cases m with
    | zero => exact ⟨[],_,_,rfl,.nil,.left miss pair tail⟩
    | succ m =>
      obtain ⟨l,r,s,h,a,b⟩ := ih m
      subst_vars
      exact ⟨_::l,r,s,rfl,.left (keep_missing miss) pair a,b⟩
  | right pair tail ih =>
    cases m with
    | zero => exact ⟨[],_,_,rfl,.nil,.right pair tail⟩
    | succ m =>
      obtain ⟨l,r,s,h,a,b⟩ := ih m
      subst_vars
      exact ⟨_::l,r,s,rfl,.right pair a,b⟩

theorem batch_end (level : Layer wire d xs todo ys more) (group : Nat) :
    ∃ left right unused, xs = left ++ right ∧
      Layer wire d left todo (ys.take (4*group)) unused ∧
      Layer wire d right unused (ys.drop (4*group)) more ∧
      min (4*group) ys.length ≤ left.length := by
  obtain ⟨l,r,u,h,a,b⟩ := cut level (4*group)
  exact ⟨l,r,u,h,a,b,by simpa only [List.length_take] using (lengths a).1⟩

-- Sorting is used only through permutation and the nondecreasing order.
def dedup : List Nat → List Nat
  | [] => []
  | i::xs => if xs.head? = some i then dedup xs else i :: dedup xs

theorem member (j : Nat) (l : List Nat) : j ∈ dedup l ↔ j ∈ l := by
  induction l with
  | nil => rfl
  | cons i l ih =>
    rw [dedup]
    split
    next eq =>
      have mem : i ∈ l := by
        cases l
        · contradiction
        · exact List.mem_cons.mpr (.inl (Option.some.inj eq).symm)
      rw [ih,List.mem_cons]
      exact ⟨Or.inr, fun h => h.elim (fun e => e.symm ▸ mem) id⟩
    next => rw [List.mem_cons,List.mem_cons,ih]

theorem strict {l : List Nat} (sorted : l.Pairwise (· ≤ ·)) :
    (dedup l).Pairwise (· < ·) := by
  induction l with
  | nil => exact .nil
  | cons i l ih =>
    obtain ⟨small,s⟩ := List.pairwise_cons.mp sorted
    rw [dedup]
    split
    · exact ih s
    next avoid =>
      refine List.pairwise_cons.mpr ⟨?_,ih s⟩
      intro j hj
      rw [member] at hj
      cases l with
      | nil => contradiction
      | cons b ls =>
        have cmp := small b (List.mem_cons.mpr (.inl rfl))
        have ne : b ≠ i := fun eq => avoid (by rw [eq];rfl)
        rcases List.mem_cons.mp hj with eq|tail
        · omega
        · have := (List.pairwise_cons.mp s).1 _ tail
          omega

private theorem fromStrict (strictly : (xs.map Prod.fst).Pairwise (· < ·))
    (small : ∀ a ∈ xs, start ≤ a.1) : Ordered start xs := by
  induction xs generalizing start with
  | nil => exact .nil
  | cons a xs ih =>
    rw [List.map_cons,List.pairwise_cons] at strictly
    exact .cons (small _ (List.mem_cons.mpr (.inl rfl)))
      (ih strictly.2 (fun b hb => strictly.1 b.1 (List.mem_map.mpr ⟨_,hb,rfl⟩)))

theorem plan {queries sorted : List Nat}
    (perm : sorted.Perm queries) (asc : sorted.Pairwise (· ≤ ·))
    (range : ∀ j ∈ queries, j < 2^n) (labels : xs.map Prod.fst = dedup sorted) :
    (∀ j, j ∈ queries ↔ j ∈ xs.map Prod.fst) ∧ Ordered 0 xs ∧ (∀ a ∈ xs, a.1 < 2^n) := by
  have mem (j : Nat) : j ∈ queries ↔ j ∈ xs.map Prod.fst := by
    rw [labels, member, perm.mem_iff]
  exact ⟨mem, fromStrict (labels.symm ▸ strict asc) (fun _ _ => Nat.zero_le _),
    fun a ha => range _ ((mem a.1).mpr (List.mem_map.mpr ⟨_,ha,rfl⟩))⟩

theorem shifts (i : Nat) :
    i >>> 1 = i / 2 ∧ i &&& 1 = i%2 ∧
    i ^^^ 1 = (if i%2 = 1 then 2*(i/2) else 2*(i/2)+1) := by
  refine ⟨Nat.shiftRight_eq_div_pow i 1, Nat.and_two_pow_sub_one_eq_mod i 1, ?_⟩
  have rem : (i ^^^ 1) % 2 = i%2 ^^^ 1 := Nat.xor_mod_two_pow (n := 1)
  have div : (i ^^^ 1) / 2 = i/2 ^^^ 0 := Nat.xor_div_two_pow (n := 1)
  rw [Nat.xor_zero] at div
  by_cases h : i%2 = 1
  · rw [h] at rem
    change (i ^^^ 1)%2 = 0 at rem
    split <;> omega
  · rw [show i%2 = 0 by omega] at rem
    change (i ^^^ 1)%2 = 1 at rem
    split <;> omega

end Q44Paths

#print axioms Q44Paths.authenticated
#print axioms Q44Paths.batch_end
#print axioms Q44Paths.plan
#print axioms Q44Paths.shifts
