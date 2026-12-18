import ReceiverTerminal
import VisitorMiddle
import MixReplay
import ProductRounds

/-! The product checks and the complete ordered byte tape of a public opening. -/
namespace ReceiverProduct
open OracleAddress HashDependencies
open JointInputs (History Bytes Request)
open M31Tower (E16)
open FrozenDecoder (Source Reading table)
open TableShape (Assignment geometry)
open CausalEvaluation (Coordinates)
open FieldStream (Block Tape)
open ChallengeFrames (digest)
open ReceiverPosition (Record)
open ScheduleDirectory (addresses sequence ids values)
open CanonicalPanels (Anchor sourceIds)
open ReceiptLog (ProductBytes report Received)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

theorem compact {d : DecodedProjection.Tile} (b : Coordinates d)
    (x : Assignment (geometry b.lo b.hi b.pos) d.positions)
    {height : ℕ} {u : Option (Fin d.positions) → Fin d.ranks → ℕ} {v : ℕ → E16}
    (pad : RankedFactors.Padded (DecodedProjection.model d) height)
    (link : RankedFactors.Linked b x u v height) {total y : E16}
    (check : OpeningReplay.Accepted total (b.factor x b.z) y) :
    OpeningReplay.Accepted total (RankedFactors.last b x u v height) y := by
  have live := RankedFactors.same b pad
  have eq := RankedFactors.live (b.lo++b.hi) b.pos x b.data.slot b.data.rank b.data.sched b.z
    u v height (fun p i h => (live p i h).2) link
  unfold RankedFactors.last
  rw [eq]
  exact check

/-- From counter 330 to the start of the compact suffix, both readers
share a single tape. The second reader starts where the first stops. -/
theorem receive {src : Fin 336 → Source} {anchors : Fin 336 → Anchor}
    {tile : Fin 336} {tape past : History} {reqs : List Request} {pre : Block}
    {bs : List Bytes} {rs : List Record} {cs chunks : List (List Reading)}
    {t : ScheduleTable.Table} {out : ReceiverTerminal.Maps}
    {raw tail : List Bool} {payload : OpeningWire.Payload}
    {calls rest : Tape} {c last : Block} {s m : ℕ} {parts : List (List E16)}
    {p q r f : SuffixWire.Plan}
    (proof : ReceiverDirectory.Session (src tile) (anchors tile) tape reqs bs rs cs)
    (start : past ⊆ tape) (head : JointPrefix.check past = some (reqs,digest pre))
    (source : 1 ≤ (src tile).digits ∧ (src tile).digits ≤ 8)
    (jobs : cs.flatten = chunks.flatten)
    (b : Coordinates (table (src tile) chunks.flatten))
    (x : Assignment (geometry b.lo b.hi b.pos) 5114)
    (room : (src tile).rows ≤ 2^(b.lo++b.hi).length)
    (built : ScheduleRemap.collect ScheduleTable.empty (ReceiverSchedules.workers (src tile) chunks) =
      some (t,out))
    (readout : OpeningWire.decode ((src tile).low+(src tile).high+13) raw = some (payload,tail))
    (full : ChallengeReplay.fits calls)
    (mixed : MixStream.check (MixStream.schedule b.lo.length (b.lo++b.hi).length 5114)
      (MixReplay.values x (MixGrammar.order (b.lo++b.hi).length 5114))
      pre 330 calls = some (c,s,rest))
    (ordered : parts.flatten = VisitorMiddle.rowDots b x rs)
    (middle : payload.q 14 = (parts.map List.sum).sum)
    (product : ProductStream.check (ProductEvents.polynomial payload.q) (ProductEvents.word b.z)
      (ProductRounds.pairs payload.pairs) (((b.lo++b.hi)++b.pos).map ProductEvents.word)
      (ProductEvents.word payload.endValue) c s rest = some (last,m,[]))
    (equal : OpeningReplay.Accepted
      (OpeningWire.run (OpeningWire.start payload.q b.z) payload.pairs ((b.lo++b.hi)++b.pos))
      (ReceiverTerminal.factor b x t out rs) payload.endValue)
    (suffix : SuffixWire.Body p q r f)
    (read : (SuffixWire.body p q r f).read tail = some suffix) :
    let claim := b.report (ChallengeReplay.log calls) payload.endValue (digest last) m
    claim.log ⊆ tape →
    (Functional tape → ¬ AuthenticatedGraph.Alias tape →
      LinkedSuffix.Checked tape tape (anchors tile).src (anchors tile).first (anchors tile).root
        claim.initial claim.digest claim.seq suffix) →
    ∃ receipt : Received src (sourceIds anchors) tape tile chunks.flatten raw,
      receipt.bs = bs ∧ receipt.rs = reqs ∧ receipt.panels = cs ∧
      receipt.firstRow = (anchors tile).first ∧ receipt.root = (anchors tile).root ∧
      report receipt.prefixBytes = claim ∧
      raw = OpeningWire.encode payload ((SuffixWire.body p q r f).encode suffix) ∧
      ∀ db : History, Functional tape → ¬ AuthenticatedGraph.Alias tape →
        OrdinaryCalls.Keeps tape db → db ⊆ tape →
          CausalEvaluation.VerifiedTile (sourceIds anchors) (FrozenDecoder.fromBytes src)
            tape db (table (src tile) chunks.flatten) := by
  intro claim members ok
  obtain ⟨mix,split,_,_,streams⟩ := MixReplay.scan b.lo.length
    (PointGrammar.errors (b.array 0)) x (MixGrammar.order (b.lo++b.hi).length 5114) full mixed
  have roomRest : ChallengeReplay.fits rest :=
    fun t ht => full t (split.symm ▸ List.mem_append_right mix ht)
  obtain ⟨_,_,_,u,h,point,answer,j,trace,final,k,a,logs,space,absorbed,draw,events,limit,rfl,endMsg⟩ :=
    ProductRounds.checked payload b.z ((b.lo++b.hi)++b.pos) roomRest product
  have count := proof.count
  rw [jobs] at count
  obtain ⟨mid,link⟩ := VisitorMiddle.products proof source jobs b x room ordered (q := payload.q) middle
  have checked := ReceiverTerminal.checked b x t out proof source jobs built room equal
  have back := compact b x (RankedFactors.frozen (src tile) _ count) link checked
  let d := addresses (sequence (src tile)) chunks
  let prod : ProductBytes (table (src tile) chunks.flatten) (src tile).rows (digest pre) raw :=
    ⟨b,x,payload,tail,readout,ChallengeReplay.log mix,digest c,s,streams,u,digest h,space,absorbed,mid,
      ChallengeReplay.log point,digest answer,j,draw,trace,digest final,k,events,limit,a,digest last,endMsg,
      ids d,values (b.lo++b.hi) x b.z d.chunks,link,back⟩
  have same : report prod = claim := by
    have e : ChallengeReplay.log calls = ChallengeReplay.log mix ++ ChallengeReplay.log rest := by
      rw [split,ChallengeReplay.log,List.map_append];rfl
    dsimp only [report,prod,claim]
    rw [e,logs]
    simp only [List.append_assoc,List.cons_append]
    rfl
  let receipt : Received src (sourceIds anchors) tape tile chunks.flatten raw :=
    ⟨past,start,reqs,digest pre,head,bs,proof.seen,cs,proof.read,jobs,count,prod,
      by rw [same]; exact members,p,q,r,f,suffix,read,(anchors tile).first,(anchors tile).root,ok⟩
  exact ⟨receipt,rfl,rfl,rfl,rfl,rfl,same,ReceiptLog.exactBytes receipt,
    fun _ => ReceiptLog.verified receipt⟩

end
end ReceiverProduct
