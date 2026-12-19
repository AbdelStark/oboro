import CheckedStages

/-! No caller-supplied successful barrier run. Attach the computed
stages at each report to the corresponding candidate buffers. -/
namespace ProposalAudit
open FieldStream (Block Tape)
open JointInputs (History)
open BarrierChain (batch advance follow)
open BarrierLevel (high folded)
open BarrierAnswer (turn next)
open ParcelWork (first)
open CheckedStages (Work)
open SuffixReplay (Linked Plans)
open SuffixStream (Trace)
open M31Tower (E16)
open HashDependencies (Digest)
open ChallengeFrames (digest)
open CausalReceipt (Proposal Output)
open ModelInputs (weights)
open SessionInputs (Files Pins Entries)
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

variable {hash : QueryStream.Hash} {db : History} {start src : ℕ} {u : Block}
    {d : DecodedProjection.Tile} {extra : Tape}

def Aligned (hash : QueryStream.Hash) (db : History) (src start : ℕ) (u : Block)
    (d : DecodedProjection.Tile) (extra : Tape) (q : CausalDraw.Inputs) : Prop :=
  ∃ (b : CausalEvaluation.Coordinates d) (shape : BaseColumns.Shape b.hi.length)
    (e f g h : Trace) (parcels : Plans shape e f g h)
    (reg : ParcelInputs.Registered db src b shape (digest u))
    (hist : History) (z : E16) (out : Digest) (n : ℕ)
    (link : Linked db src u shape e f g h parcels)
    (sa sb sc : FoldStream.Step) (root : Block),
    BarrierChain.run hash start reg hist z out n link sa sb sc root = some extra ∧
  ∃ a, batch hash start 0 (size := 13) (p := SuffixReplay.plan shape 0 e)
      (b.report hist z out n).initial parcels.1
      (first reg hist z out n link.first) (high b shape) sa = some a ∧
  ∃ c, batch hash start 1 (size := 9) (p := SuffixReplay.plan CellReplay.folded 1 f)
      (advance a) parcels.2.1 (follow a link.second) (folded a.zs) sb = some c ∧
  ∃ t, batch hash start 2 (size := 5) (p := SuffixReplay.plan CellReplay.folded 2 g)
      (advance c) parcels.2.2.1 (follow c link.third) (folded c.zs) sc = some t ∧
    q = ⟨turn a,turn c,turn t,next t⟩

theorem computed (w : Work hash db src start u d extra) {q : CausalDraw.Inputs}
    (raw : BarrierPayload.read extra = some q) : Aligned hash db src start u d extra q := by
  obtain ⟨b,shape,e,f,g,h,parcels,reg,hist,z,out,n,link,sa,sb,sc,root,done_⟩ := w
  obtain ⟨a,ga,c,gc,t,gt,eq⟩ := BarrierAnswer.recovered done_
  exact ⟨b,shape,e,f,g,h,parcels,reg,hist,z,out,n,link,sa,sb,sc,root,done_,
    a,ga,c,gc,t,gt,Option.some.inj (raw.symm.trans eq)⟩

abbrev Match {a : Files} {p : Pins} {h : a.registry.size = 569653} {i : Fin 336}
    {files : WeightRows.Files} {tile : TileInputs.Tile}
    (r : TileInputs.Result a p files h db i tile hash) (q : CausalDraw.Inputs) :=
  let loc := ModelImage.anchors (TileInputs.model a h) i
  Aligned hash db loc.src loc.first (SessionHash.descriptor hash a p h i).root
    (FrozenDecoder.table (WeightBasis.sources (TileInputs.model a h) files i) r.panels) r.barriers q

theorem registered {a : Files} {p : Pins} {h : a.registry.size = 569653}
    {w : ModelInputs.Data} {inv : Block} {salt : ℕ → Block} {proposals : Fin 336 → Proposal}
    {ts : Fin 336 → TileInputs.Tile} {xs : Fin 336 → Output}
    {rs : SessionScan.Reports a p (weights w) h db ts hash}
    {entries : Entries} {ids : Fin 5 → List ℕ}
    (ok : CausalReceipt.register hash a p h w inv db salt proposals =
      some (xs,⟨ts,entries,ids,rs⟩)) (i : Fin 336) :
    Match (rs i) (proposals i).arithmetic := by
  have observed := (OrderedReader.registered (CausalReceipt.registered ok).1).2.2.2
  exact computed (CheckedStages.all observed i) (BarrierAnswer.registered ok i)

end
end ProposalAudit
