import BarrierAnswer

/-! Extract the exact three transitions and terminal check from the
tile report returned by the registered receiver. -/
namespace CheckedStages
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open JointInputs (History)
open HashDependencies (Digest)
open M31Tower (E16)
open FrozenDecoder (table)
open SuffixReplay (Linked Plans)
open SuffixStream (Trace)
open TileInputs (Tile model)
open ModelImage (anchors)
open SessionHash (descriptor)
open SessionInputs (Files Pins)
noncomputable section
set_option maxHeartbeats 900000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

def Work (hash : QueryStream.Hash) (db : History) (src start : ℕ) (u : Block)
    (d : DecodedProjection.Tile) (extra : Tape) : Prop :=
  ∃ (b : CausalEvaluation.Coordinates d) (shape : BaseColumns.Shape b.hi.length)
    (e f g h : Trace) (parcels : Plans shape e f g h)
    (reg : ParcelInputs.Registered db src b shape (digest u))
    (hist : History) (z : E16) (out : Digest) (n : ℕ)
    (link : Linked db src u shape e f g h parcels)
    (sa sb sc : FoldStream.Step) (root : Block),
    BarrierChain.run hash start reg hist z out n link sa sb sc root = some extra

variable {a : Files} {p : Pins} {files : WeightRows.Files} {inv : Digest}
    {db : History} {i : Fin 336} {h : a.registry.size = 569653} {tile : Tile}
    {hash : QueryStream.Hash} {r : TileInputs.Result a p files h db i tile hash}

abbrev Job (r : TileInputs.Result a p files h db i tile hash) :=
  let loc := anchors (model a h) i
  Work hash db loc.src loc.first (descriptor hash a p h i).root
    (table (WeightBasis.sources (model a h) files i) r.panels) r.barriers

theorem computed
    {reg : ModelImage.Enrolled db inv (digest p.registry) (model a h)}
    {file : WeightRows.Manifest db (model a h) files}
    {fn : HashDependencies.Functional db} {clean : ¬ AuthenticatedGraph.Alias db}
    (ok : TileInputs.check hash h reg file fn clean i tile = some r) :
    Job r := by
  unfold TileInputs.check at ok
  obtain ⟨⟨_,_⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨⟨_,_,_⟩,_⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨_⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨_⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨_⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨⟨_,_,_,_,_,_,_,_⟩,_⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨⟨_,_,_,_,_,_,_,_⟩,_⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨_⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨⟨_,_⟩,_⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨_,_⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨⟨_,_⟩,_⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨_⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨_⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨_⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨_,done_⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨_⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  cases Option.some.inj ok
  exact ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,done_⟩

theorem all {w : ModelInputs.Data} {inv : Block} {ts : Fin 336 → Tile}
    {rs : SessionScan.Reports a p (ModelInputs.weights w) h db ts hash}
    {entries : SessionInputs.Entries} {ids : Fin 5 → List ℕ}
    (ok : ModelInputs.run hash a p h w inv db ts = some (entries,ids,rs)) :
    ∀ j, Job (rs j) := by
  unfold ModelInputs.run at ok
  split at ok
  · rename_i valid
    split at ok
    · rename_i seen
      split at ok
      · split at ok
        · have pin := (ModelInputs.admitted valid seen).2.2.2
          exact fun j => computed ((SessionScan.received ok pin).1 j)
        · contradiction
      · contradiction
    · contradiction
  · contradiction

end
end CheckedStages
