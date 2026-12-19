import TileInputs

/-! Join the complete receipts at the same seven strings, without taking any
per-tile parser results as input. Logs count calls with multiplicity. -/
namespace SessionScan
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (log)
open QueryStream (Hash replay)
open JointInputs (History)
open HashDependencies (Digest)
open SessionInputs (Files Pins Entries calls)
open EmbeddingPaths (Pin)
open OracleAddress HashDependencies
open TileInputs (Tile Result model)
open WireOctets (view)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

def collect {n : ℕ} {α : Fin n → Type} (f : ∀ i, Option (α i)) :
    Option (∀ i, α i) :=
  if h : (List.finRange n).all (fun i => (f i).isSome) = true then
    some (fun i => (f i).get (List.all_eq_true.mp h i (List.mem_finRange i)))
  else none

theorem collected {n : ℕ} {α : Fin n → Type} {f : ∀ i, Option (α i)} {rs : ∀ i, α i}
    (ok : collect f = some rs) (i : Fin n) : f i = some (rs i) := by
  unfold collect at ok
  split at ok
  · cases ok
    exact (Option.some_get _).symm
  · cases ok

variable {a : Files} {p : Pins} {h : a.registry.size = 569653} {files : WeightRows.Files}
    {db : History} {inv : Digest} {ts : Fin 336 → Tile} {hash : Hash}

abbrev Reports (a : Files) (p : Pins) (files : WeightRows.Files)
    (h : a.registry.size = 569653) (db : History) (ts : Fin 336 → Tile) (hash : Hash) :=
  ∀ i, Result a p files h db i (ts i) hash

def ledger (rs : Reports a p files h db ts hash) :=
  calls a p ++ (List.finRange 336).flatMap (fun i => (rs i).tape)

theorem counted (rs : Reports a p files h db ts hash) :
    (ledger rs).length = 7 + ∑ i, (rs i).tape.length := by
  rw [ledger,List.length_append,SessionInputs.count,List.length_flatMap,← List.ofFn_eq_map,
    List.sum_ofFn]

theorem allowance (rs : Reports a p files h db ts hash) {extra : ℕ}
    (left : 7 + extra ≤ ReceiptCount.remainder) :
    (ledger rs).length + extra ≤ PublicReceiver.perSession := by
  rw [counted,Nat.add_right_comm]
  exact ReceiptCount.session (cost := fun i => (rs i).tape.length)
    (fun i => TileInputs.bounded (rs i)) left

theorem history (rs : Reports a p files h db ts hash)
    (shared : replay hash (calls a p) = true) (seen : log (calls a p) ⊆ db) :
    replay hash (ledger rs) = true ∧ log (ledger rs) ⊆ db := by
  have rest (l : List (Fin 336)) :
      replay hash (l.flatMap (fun i => (rs i).tape)) = true ∧
        log (l.flatMap (fun i => (rs i).tape)) ⊆ db := by
    induction l with
    | nil => exact ⟨rfl,List.nil_subset _⟩
    | cons i l ih =>
      have hit := TileInputs.matched (rs i)
      rw [List.flatMap_cons,QueryStream.appended,hit.1,ih.1,QueryReplay.split]
      exact ⟨rfl,hit.2,ih.2⟩
  have full := rest (List.finRange 336)
  rw [ledger,QueryStream.appended,shared,full.1,QueryReplay.split]
  exact ⟨rfl,seen,full.2⟩

open scoped Classical in
def run (hash : Hash) (size : a.registry.size = 569653)
    (registered : ModelImage.Enrolled db inv (digest p.registry) (model a size))
    (manifest : WeightRows.Manifest db (model a size) files)
    (fn : Functional db) (clean : ¬ AuthenticatedGraph.Alias db)
    (ts : Fin 336 → Tile) :
    Option (Entries × (Fin 5 → List ℕ) × Reports a p files size db ts hash) := do
  let (entries,ids) ← SessionInputs.check hash a p
  guard (log (calls a p) ⊆ db)
  let rs ← collect (fun i => TileInputs.check hash size registered manifest fn clean i (ts i))
  return (entries,ids,rs)

variable {reg : ModelImage.Enrolled db inv (digest p.registry) (model a h)}
    {file : WeightRows.Manifest db (model a h) files}
    {fn : Functional db} {clean : ¬ AuthenticatedGraph.Alias db}
    {rs : Reports a p files h db ts hash} {entries : Entries} {ids : Fin 5 → List ℕ}

theorem received
    (ok : run hash h reg file fn clean ts = some (entries,ids,rs)) :
    let x := model a h
    let src := WeightBasis.sources x files
    Pin db (digest p.catalog) (CatalogWire.encode x (digest p.registry)
      (CatalogWire.norms (CatalogRows.compute src))) →
    (∀ i, TileInputs.check hash h reg file fn clean i (ts i) = some (rs i)) ∧
    replay hash (ledger rs) = true ∧ log (ledger rs) ⊆ db ∧
    (ledger rs).length ≤ PublicReceiver.perSession ∧
    ∃ s : ArchiveTape.Session src db, s.x = x ∧ s.m = digest p.registry ∧
      s.pin = digest p.catalog ∧ s.bytes = view a.catalog ∧ s.data = entries ∧
      s.req = digest ∘ p.requests ∧ s.tokens = ids ∧
      s.raw = (fun i => view (ts i).body) ∧ s.panels = fun i => (rs i).panels := by
  intro x src norms
  simp only [run,Option.bind_eq_bind,Option.bind_eq_some_iff,guard,
    Option.pure_def,Option.some.injEq,Prod.mk.injEq] at ok
  obtain ⟨⟨ys,zs⟩,shared,u,seen,rr,done,rfl,rfl,rfl⟩ := ok
  split at seen <;> cases seen
  rename_i sub
  obtain ⟨_,answers,_⟩ := SessionInputs.checked shared sub
  obtain ⟨matchAll,recorded⟩ := history rr answers sub
  have cap := allowance rr (extra := 0) (by decide)
  rw [Nat.add_zero] at cap
  refine ⟨collected done,matchAll,recorded,cap,?_⟩
  exact SessionInputs.session h shared sub (fun i => (ts i).body)
    (fun i => (rr i).panels) reg file norms (fun i => (rr i).valid.read)

theorem many {n budget : ℕ} (allowed : budget ≤ 2^100) (sessions : n ≤ 2^20)
    {images : Fin n → Files} {pins : Fin n → Pins} {models : Fin n → WeightRows.Files}
    {sizes : ∀ j, (images j).registry.size = 569653} {histories : Fin n → History}
    {tiles : Fin n → Fin 336 → Tile}
    (reports : ∀ j, Reports (images j) (pins j) (models j) (sizes j) (histories j) (tiles j) hash)
    {extra : Fin n → ℕ} (capacity : ∀ j, 7 + extra j ≤ ReceiptCount.remainder) :
    budget + 2 + ∑ j, ((ledger (reports j)).length + extra j) ≤ HashDependencies.Calls := by
  refine le_trans (Nat.add_le_add_left (Finset.sum_le_sum (s := Finset.univ)
    (fun j _ => allowance (reports j) (capacity j))) _) ?_
  rw [Finset.sum_const,Finset.card_univ,Fintype.card_fin,smul_eq_mul]
  exact PublicReceiver.allowance allowed sessions

end
end SessionScan
