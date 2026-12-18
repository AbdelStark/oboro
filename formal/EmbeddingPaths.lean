import AuthenticatedGraph

/-! Binding of pinned bytes and the salted public embedding lookup.
The verifier consumes siblings from the leaf to the root. -/
namespace EmbeddingPaths
open HashDependencies Q44Paths ReachableColumns
open JointInputs (History)
open AuthenticatedGraph (Alias Broken)
open ColumnCells (u32 u64)
open M31Tower (F)
noncomputable section
set_option maxHeartbeats 550000
set_option exponentiation.threshold 512
set_option maxRecDepth 8192

variable {db : History} {i n : ℕ} {a root : Digest} {sibs : List Digest}

def Pin (db : History) (v : Digest) (bits : List Bool) :=
  ∃ x, (x,v) ∈ db ∧ OracleAddress.wire x = bits

/-- Applies separately to the registry, norm catalog, request and any
re-read frame, including a comparison across different sessions. -/
theorem pinned {xs ys : List Bool} (clean : ¬ Alias db) (h : Pin db a xs) (k : Pin db a ys) :
    xs = ys := by
  obtain ⟨x,seen,rfl⟩ := h
  obtain ⟨y,read,rfl⟩ := k
  exact congrArg _ (Classical.byContradiction fun diff => clean ⟨x,y,a,seen,read,diff⟩)

/-- The index parity determines the order of the children. -/
inductive Climb (db : History) : ℕ → Digest → List Digest → Digest → Prop where
  | finish {i : ℕ} {a : Digest} : Climb db i a [] a
  | step {i : ℕ} {a : Digest} {sibs : List Digest} {root b t : Digest} :
      Pin db t (if i % 2 = 0 then parent a b else parent b a) →
      Climb db (i / 2) t sibs root → Climb db i a (b :: sibs) root

theorem walk (path : Climb db i a sibs root) :
    Walk OracleAddress.wire db sibs.length [(i,a)] sibs [(i / 2^sibs.length,root)] := by
  induction path with
  | finish => simp only [List.length_nil,pow_zero,Nat.div_one]; exact .zero
  | @step i a sibs root b t pin _ ih =>
    rw [List.length_cons,pow_succ',← Nat.div_div_eq_div_mul]
    by_cases h : i % 2 = 0
    · rw [ite_eq_left h] at pin
      have eq : i = 2 * (i / 2) := by omega
      exact Walk.succ (ys := [(i/2,t)])
        (by nth_rw 1 [eq]
            exact Layer.left (by simp) pin .nil) ih
    · rw [ite_eq_right h] at pin
      have eq : i = 2 * (i / 2) + 1 := by omega
      exact Walk.succ (ys := [(i/2,t)])
        (by nth_rw 1 [eq]
            exact Layer.right pin .nil) ih

abbrev Row := Fin 4096 → Fin 65536

def cells (r : Row) : Fin 4096 → F := fun j => (r j).val

theorem promote : Function.Injective cells := by
  intro u v h
  funext j
  apply Fin.ext
  have eq := congrArg ZMod.val (congrFun h j)
  have size (w : Fin 65536) : w.val < M31Tower.p :=
    lt_trans w.isLt (by decide)
  simpa only [cells,ZMod.val_natCast,Nat.mod_eq_of_lt (size _)] using eq

def Checked (db : History) (root : Digest) (i : ℕ) (u : Row) :=
  i < 128256 ∧ ∃ salt a sibs, sibs.length = 17 ∧
    Pin db a (salted (u32 4) (u32 4096) (u64 i) salt (BaseColumns.pack 32 (cells u))) ∧
    Climb db i a sibs root

theorem singleton {u : Row} (accepted : Checked db root i u) :
    BaseColumns.Bundle db 4 17 root (fun _ => cells u) [i] := by
  obtain ⟨bound,salt,d,digs,depth,seen,steps⟩ := accepted
  have seq := walk steps
  rw [depth] at seq
  refine ⟨[(i,d)],[(i / 2^17,root)],digs,fun _ => Iff.rfl,.cons (Nat.zero_le _) .nil,
    ?_,?_,seq,rfl⟩
  · intro j hj
    obtain rfl := List.mem_singleton.mp hj
    exact lt_trans bound (by decide)
  · intro j h hj
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (List.mem_singleton.mp hj)
    obtain ⟨x,recx,bytes⟩ := seen
    exact ⟨x,salt,recx,bytes⟩

def Registered (db : History) (root : Digest) (weights : ℕ → Row) :=
  BaseColumns.Bundle db 4 17 root (fun j => cells (weights j)) (List.range (2^17))

theorem embedding {w : ℕ → Row} {u : Row} (ok : ¬ Broken db)
    (source : Registered db root w) (proof : Checked db root i u) : u = w i := by
  apply promote
  by_contra diff
  have h : i < 2^17 := lt_trans proof.1 (by decide)
  exact ok (.inr (.inr ⟨4,17,4096,root,_,_,[i],⟨i,h⟩,source,
    singleton proof,List.mem_singleton_self _,diff⟩))

/-- Repeated tokens may have independent supplied paths. No change of
order, token deduplication or batching assumption is needed. -/
theorem inputs {w : ℕ → Row} {tokens : List ℕ} {rows : List Row}
    (ok : ¬ Broken db) (source : Registered db root w)
    (received : List.Forall₂ (Checked db root) tokens rows) : rows = tokens.map w := by
  induction received with
  | nil => rfl
  | cons checked _ ih => rw [List.map_cons,embedding ok source checked,ih]


end
end EmbeddingPaths
