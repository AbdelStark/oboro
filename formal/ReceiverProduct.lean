import ReceiverTerminal
import VisitorMiddle
import MixReplay
import ProductRounds
import FoldLevel
import PanelDirectory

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

theorem consumed {calls rest : Tape} {used : History} {m : ℕ}
    (cut : ChallengeReplay.log calls = used ++ ChallengeReplay.log rest)
    (len : calls.length+330 = m + rest.length) :
    (ChallengeReplay.log calls).take (m-330) = used := by
  have e := congrArg List.length cut
  simp only [ChallengeReplay.log,List.length_map,List.length_append] at e
  rw [cut,show m-330=used.length by omega,List.take_left]

/-- From initialization to the last column expansion, each reader starts
at the exact remainder and counter returned by its predecessor. -/
theorem receive {src : Fin 336 → Source} {anchors : Fin 336 → Anchor}
    {tile : Fin 336} {tape : History} {entries : List PrefixStream.Request} {pre : Block}
    {d : PanelStream.Tile} {ps : List PanelStream.Panel}
    {rs : List Record} {chunks : List (List Reading)}
    {t : ScheduleTable.Table} {out : ReceiverTerminal.Maps}
    {raw tail : List Bool} {payload : OpeningWire.Payload}
    {all calls rest remaining : Tape} {c last stop : Block} {s m endSeq : ℕ} {parts : List (List E16)}
    {p q r f : SuffixWire.Plan}
    (valid : ChallengeReplay.fits all)
    (start : PanelStream.check d ps all = some (entries,pre,calls))
    (shape : PanelMessages.same d (src tile))
    (registered : PanelMessages.anchor d = anchors tile)
    (height : 1024 ≤ (src tile).rows) (width : 4096 ≤ (src tile).k)
    (sizes : ChallengeReplay.fits (PanelStream.inputs d ps))
    (seen : ChallengeReplay.log (PanelStream.inputs d ps) ⊆ tape)
    (reads : PanelDirectory.Reads d (src tile) tape entries ps rs)
    (source : 1 ≤ (src tile).digits ∧ (src tile).digits ≤ 8)
    (jobs : (PanelDirectory.groups (src tile) (ps.map (PanelMessages.bytes d))).flatten =
      chunks.flatten)
    (b : Coordinates (table (src tile) chunks.flatten))
    (x : Assignment (geometry b.lo b.hi b.pos) 5114)
    (room : (src tile).rows ≤ 2^(b.lo++b.hi).length)
    (built : ScheduleRemap.collect ScheduleTable.empty (ReceiverSchedules.workers (src tile) chunks) =
      some (t,out))
    (readout : OpeningWire.decode ((src tile).low+(src tile).high+13) raw = some (payload,tail))
    (mixed : MixStream.check (MixStream.schedule b.lo.length (b.lo++b.hi).length 5114)
      (MixReplay.values x (MixGrammar.order (b.lo++b.hi).length 5114))
      pre 330 calls = some (c,s,rest))
    (ordered : parts.flatten = VisitorMiddle.rowDots b x rs)
    (middle : payload.q 14 = (parts.map List.sum).sum)
    (product : ProductStream.check (ProductEvents.polynomial payload.q) (ProductEvents.word b.z)
      (ProductRounds.pairs payload.pairs) (((b.lo++b.hi)++b.pos).map ProductEvents.word)
      (ProductEvents.word payload.endValue) c s rest = some (last,m,remaining))
    (equal : OpeningReplay.Accepted
      (OpeningWire.run (OpeningWire.start payload.q b.z) payload.pairs ((b.lo++b.hi)++b.pos))
      (ReceiverTerminal.factor b x t out rs) payload.endValue)
    (suffix : SuffixWire.Body p q r f)
    (read : (SuffixWire.body p q r f).read tail = some suffix) :
    let bs := ps.map (PanelMessages.bytes d)
    let cs := PanelDirectory.groups (src tile) bs
    let claim := b.report ((ChallengeReplay.log calls).take (m-330)) payload.endValue (digest last) m
    ChallengeReplay.log all ⊆ tape →
    (Functional tape → ¬ AuthenticatedGraph.Alias tape →
      FoldLevel.scanned tape (anchors tile).src (anchors tile).first (anchors tile).root
        claim.initial suffix last m remaining stop endSeq) →
    ∃ receipt : Received src (sourceIds anchors) tape tile chunks.flatten raw,
      receipt.bs = bs ∧ receipt.rs = entries.map PrefixReplay.request ∧
      receipt.panels = cs ∧ receipt.past = ChallengeReplay.log (all.take 331) ∧
      receipt.firstRow = (anchors tile).first ∧ receipt.root = (anchors tile).root ∧
      report receipt.prefixBytes = claim ∧
      raw = OpeningWire.encode payload ((SuffixWire.body p q r f).encode suffix) ∧
      (Functional tape → ¬ AuthenticatedGraph.Alias tape → all.length = endSeq + 1) ∧
      ∀ db : History, Functional tape → ¬ AuthenticatedGraph.Alias tape →
        OrdinaryCalls.Keeps tape db → db ⊆ tape →
          CausalEvaluation.VerifiedTile (sourceIds anchors) (FrozenDecoder.fromBytes src)
            tape db (table (src tile) chunks.flatten) := by
  intro bs cs claim within ok
  have init := (PanelStream.checked start).1
  have proof := PanelDirectory.session shape height width valid start sizes seen reads
  rw [registered] at proof
  obtain ⟨front,whole,len,head,_,_⟩ := PrefixReplay.checked valid init
  rw [whole,ChallengeReplay.log,List.map_append] at within
  obtain ⟨start,members⟩ := List.append_subset.mp within
  change ChallengeReplay.log calls ⊆ tape at members
  have full : ChallengeReplay.fits calls :=
    fun t ht => valid t (whole.symm ▸ List.mem_append_right front ht)
  obtain ⟨mix,split,ms,_,streams⟩ := MixReplay.scan b.lo.length
    (PointGrammar.errors (b.array 0)) x (MixGrammar.order (b.lo++b.hi).length 5114) full mixed
  have roomRest : ChallengeReplay.fits rest :=
    fun t ht => full t (split.symm ▸ List.mem_append_right mix ht)
  obtain ⟨roomLeft,ps,_,u,h,point,answer,j,trace,final,k,a,logs,space,absorbed,draw,events,limit,rfl,endMsg⟩ :=
    ProductRounds.checked payload b.z ((b.lo++b.hi)++b.pos) roomRest product
  have duration : calls.length + 330 = k+1 + remaining.length := by
    rw [split,List.length_append]
    omega
  have count := proof.count
  rw [jobs] at count
  obtain ⟨mid,link⟩ := VisitorMiddle.products proof source jobs b x room ordered (q := payload.q) middle
  have checked := ReceiverTerminal.checked b x t out proof source jobs built room equal
  have back := compact b x (RankedFactors.frozen (src tile) _ count) link checked
  let directory := addresses (sequence (src tile)) chunks
  let prod : ProductBytes (table (src tile) chunks.flatten) (src tile).rows (digest pre) raw :=
    ⟨b,x,payload,tail,readout,ChallengeReplay.log mix,digest c,s,streams,u,digest h,space,absorbed,mid,
      ChallengeReplay.log point,digest answer,j,draw,trace,digest final,k,events,limit,a,digest last,endMsg,
      ids directory,values (b.lo++b.hi) x b.z directory.chunks,link,back⟩
  have cut : ChallengeReplay.log calls = (report prod).log ++ ChallengeReplay.log remaining := by
    rw [split,ChallengeReplay.log,List.map_append]
    change ChallengeReplay.log mix ++ ChallengeReplay.log rest = _
    rw [logs]
    dsimp only [report,prod,CausalEvaluation.Coordinates.report]
    simp only [List.append_assoc,List.cons_append,List.nil_append]
  have same : report prod = claim := by
    have e := consumed cut duration
    dsimp only [claim]
    rw [e]
    rfl
  rw [cut] at members
  obtain ⟨before,after⟩ := List.append_subset.mp members
  have scan := fun fn safe => FoldLevel.complete roomLeft after (ok fn safe)
  let receipt : Received src (sourceIds anchors) tape tile chunks.flatten raw :=
    ⟨ChallengeReplay.log front,start,entries.map PrefixReplay.request,digest pre,head,bs,proof.seen,cs,proof.read,jobs,count,prod,
      before,p,q,r,f,suffix,read,(anchors tile).first,(anchors tile).root,fun fn safe => (scan fn safe).2⟩
  have selected : all.take 331 = front := by rw [whole,← len,List.take_left]
  refine ⟨receipt,rfl,rfl,rfl,by rw [selected],rfl,rfl,same,ReceiptLog.exactBytes receipt,?_,
    fun _ => ReceiptLog.verified receipt⟩
  intro fn safe
  have := (scan fn safe).1
  rw [whole,List.length_append]
  omega

end
end ReceiverProduct
