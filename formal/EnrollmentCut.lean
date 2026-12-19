import ActualCut

/-! The setup and the current adapter calls discharge the shared log checks.
    The fixed-file guarantee supplies functionality and absence of aliases. -/
namespace EnrollmentCut
open OracleAddress HashDependencies
open CallOrder
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (log)
open JointInputs (History)
open TileInputs (Tile model)
open SessionInputs (Files Pins Entries)
open SessionScan (Reports collect)
open ModelInputs (Data weights)
open CausalReceipt (Proposal Output)
open QueryStream (Hash)
noncomputable section
set_option maxHeartbeats 1600000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

theorem gather {n : ℕ} {α : Fin n → Type} {f : ∀ i, Option (α i)} {rs : ∀ i, α i}
    (ok : ∀ i, f i = some (rs i)) : collect f = some rs := by
  have all : (List.finRange n).all (fun i => (f i).isSome) = true :=
    List.all_eq_true.mpr (fun i _ => by simp [ok i])
  rw [collect,dite_eq_left all]
  exact congrArg some (funext fun i => Option.get_of_eq_some _ (ok i))

def requests (a : Files) (p : Pins) : Tape :=
  List.ofFn fun i => (a.requests i,p.requests i)

def pins (v : Batch) (expected : Tape) :=
  v.accepted && decide (expected.length = 5 ∧ (bins v).pins = expected)

theorem covered {a b : Tape} {db : History} (part : a ⊆ b) (seen : log b ⊆ db) :
    log a ⊆ db := by
  intro x hx
  obtain ⟨r,h,rfl⟩ := List.mem_map.mp hx
  exact seen (List.mem_map_of_mem (part h))

variable {a : Files} {p : Pins} {h : a.registry.size = 569653} {w : Data}
    {db : History} {hash : Hash} {inv : Block} {salt : ℕ → Block}
    {setup : Tape} {v : Batch} {proposals : Fin 336 → Proposal} {xs : Fin 336 → Output}
    {entries : Entries} {ids : Fin 5 → List ℕ}

theorem current (pass : pins v (requests a p) = true) (seen : log (CallOrder.sequence v) ⊆ db) :
    v.accepted = true ∧ log (requests a p) ⊆ db := by
  simp only [pins,Bool.and_eq_true,decide_eq_true_eq] at pass
  refine ⟨pass.1,covered ?_ seen⟩
  rw [← pass.2.2]
  apply List.Subset.trans _ (partition v).subset
  exact (List.sublist_append_left ..).subset

theorem session (modelSeen : log (ModelInputs.ledger a p (model a h) w inv) ⊆ db)
    (req : log (requests a p) ⊆ db) : log (SessionInputs.calls a p) ⊆ db := by
  have both := (QueryReplay.split _ _).mpr ⟨modelSeen,req⟩
  refine covered ?_ both
  intro t ht
  simp only [SessionInputs.calls,List.mem_cons] at ht
  simp only [ModelInputs.ledger,List.mem_append,List.mem_cons]
  rcases ht with e|e|last
  · exact .inl (.inr (.inr (.inl e)))
  · exact .inl (.inr (.inr (.inr (.inl e))))
  · exact .inr last

abbrev tiles (xs : Fin 336 → Output) := fun i => (xs i).tile

def enrollment (hash : Hash) (a : Files) (p : Pins) (h : a.registry.size = 569653)
    (w : Data) (inv : Block) (salt : ℕ → Block) :=
  ModelInputs.ledger a p (model a h) w inv ++ (EmbeddingStream.tree hash w.embedding salt).2

structure Parts (hash : Hash) (a : Files) (p : Pins) (h : a.registry.size = 569653)
    (w : Data) (inv : Block) (salt : ℕ → Block) (db : History) (setup : Tape) (v : Batch)
    (proposals : Fin 336 → Proposal) (xs : Fin 336 → Output)
    (entries : Entries) (ids : Fin 5 → List ℕ)
    (rs : Reports a p (weights w) h db (tiles xs) hash) : Prop where
  paid : (enrollment hash a p h w inv salt).Subperm setup
  now : pins v (requests a p) = true
  embedding : EmbeddingStream.check hash w.embedding salt
    (BarrierChain.block (ModelImage.embeddingRoot (model a h))) = true
  modelOK : ModelInputs.check hash a p h w inv = true
  header : SessionInputs.check hash a p = some (entries,ids)
  issue : ∀ i, CausalReceipt.issue hash a p h (weights w) i (proposals i) = some (xs i)
  tile : ∀ (reg : ModelImage.Enrolled db (digest inv) (digest p.registry) (model a h))
    (file : WeightRows.Manifest db (model a h) (weights w)) (fn : Functional db)
    (clean : ¬ AuthenticatedGraph.Alias db) (i : Fin 336),
    TileInputs.check hash h reg file fn clean i (tiles xs i) = some (rs i)
  exactCalls : ∀ i, (xs i).calls = (rs i).barriers

variable {rs : Reports a p (weights w) h db (tiles xs) hash}

theorem reader (good : FixedModel.Correct (weights w) db)
    (parts : Parts hash a p h w inv salt db setup v proposals xs entries ids rs)
    (modelSeen : log (ModelInputs.ledger a p (model a h) w inv) ⊆ db)
    (shared : log (SessionInputs.calls a p) ⊆ db) :
    ModelInputs.run hash a p h w inv db (tiles xs) = some (entries,ids,rs) := by
  obtain ⟨fn,clean,_⟩ := good
  have auth := ModelInputs.admitted parts.modelOK modelSeen
  have all := gather (parts.tile auth.1 auth.2.1 fn clean)
  rw [ModelInputs.run,dite_eq_left parts.modelOK,dite_eq_left modelSeen,
    dite_eq_left fn,dite_eq_left clean]
  simp [SessionScan.run,parts.header,shared,all]

theorem assemble (good : FixedModel.Correct (weights w) db)
    (parts : Parts hash a p h w inv salt db setup v proposals xs entries ids rs)
    (paid : log setup ⊆ db) (step : log (CallOrder.sequence v) ⊆ db) :
    v.accepted = true ∧ CausalReceipt.register hash a p h w inv db salt proposals =
      some (xs,⟨tiles xs,entries,ids,rs⟩) := by
  obtain ⟨accepted,req⟩ := current parts.now step
  obtain ⟨modelSeen,treeSeen⟩ := (QueryReplay.split _ _).mp (covered parts.paid.subset paid)
  have read := reader good parts modelSeen (session modelSeen req)
  have issued : collect (fun i => SessionHash.generate hash a p h (weights w) i
        (CausalReceipt.offers proposals xs i)) = some (tiles xs) :=
    gather fun i => (CausalReceipt.issued (parts.issue i)).2.2
  have reg : OrderedReader.register hash a p h w inv db salt (CausalReceipt.offers proposals xs)
      = some ⟨tiles xs,entries,ids,rs⟩ := by
    simp [OrderedReader.register,parts.embedding,treeSeen,issued,read]
  refine ⟨accepted,?_⟩
  have all := gather parts.issue
  simp [CausalReceipt.register,all,reg,parts.exactCalls]

end
end EnrollmentCut
