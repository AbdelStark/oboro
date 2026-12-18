import ReceiptLog
import PackingCost

/-! Derive the panel conditions from the recorded SHA-512 operands,
the frozen schedule and successful bit and word decoding. -/
namespace CanonicalPanels
open JointInputs JointPrefix OracleAddress HashDependencies TranscriptHistory
open FrozenDecoder (Reading Source cohort)
open ExpansionMasks (octets byte)
noncomputable section

set_option maxHeartbeats 800000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {past db : History} {last : Digest} {rs : List Request} {s : Source}
  {b : Bytes} {xs : List Reading}

theorem layout (ok : check past = some (rs,last)) :
    rs.map Request.count = sizes schedule := by
  rcases past with _|⟨⟨x,v⟩,log⟩
  · simp [JointPrefix.check] at ok
  rw [JointPrefix.check] at ok
  split at ok
  · next eq =>
    subst x
    have stages : Chain (fun _ => last) ((initial,v)::log) 0 v [(initial,v)] :=
      .start List.mem_cons_self
    exact (checked stages (List.subset_cons_of_subset _ (List.Subset.refl _)) ok).2.1
  · cases ok

theorem lengths (ok : check past = some (rs,last)) :
    ∀ r ∈ rs, 31 ≤ r.count ∧ r.count ≤ 32 := by
  have limits : (sizes schedule).all (fun n => decide (31 ≤ n ∧ n ≤ 32)) := by decide +kernel
  rw [← layout ok] at limits
  exact fun _ h => of_decide_eq_true (List.all_eq_true.mp limits _ (List.mem_map_of_mem h))

private theorem mapped {A B : Type} {f : A → Option B} {as : List A} {bs : List B}
    (ok : as.mapM f = some bs) : List.Forall₂ (fun i r => f i = some r) as bs := by
  induction as generalizing bs with
  | nil =>
    simp at ok
    cases ok
    exact .nil
  | cons a as ih =>
    rw [List.mapM_cons] at ok
    obtain ⟨x,hx,h⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨ys,hy,e⟩ := Option.bind_eq_some_iff.mp h
    change some (x::ys) = some bs at e
    cases e
    exact .cons hx (ih hy)

private theorem collects {A B : Type} {P : A → B → Prop} {as : List A} {bs : List B}
    (all : List.Forall₂ P as bs) : ∀ a ∈ as, ∃ b ∈ bs, P a b := by
  induction all with
  | nil => simp
  | cons h _ ih =>
    intro i hi
    rcases List.mem_cons.mp hi with rfl | m
    · exact ⟨_,List.mem_cons_self,h⟩
    obtain ⟨y,hy,p⟩ := ih i m
    exact ⟨y,List.mem_cons_of_mem _ hy,p⟩

theorem consumed (ok : cohort s b = some xs) :
    8*(16+b.rows.length*(s.rows/256)) ≤ b.frame.val.length ∧
    xs.length = b.rows.length ∧
    (∀ i : Fin b.rows.length, (b.rows.get i).val.length = 16*s.k) ∧
    ∀ x ∈ xs, FrozenDecoder.ready s x := by
  unfold cohort at ok
  obtain ⟨_,_,a⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨positions,frame,d⟩ := Option.bind_eq_some_iff.mp a
  obtain ⟨_,_,e⟩ := Option.bind_eq_some_iff.mp d
  obtain ⟨events,rows,test⟩ := Option.bind_eq_some_iff.mp e
  split at test
  · next valid =>
    change some events = some xs at test
    cases test
    have low := PackingCost.frame_lower frame
    have byteCount : (FrozenDecoder.bytes b.frame).size = b.frame.val.length / 8 := by
      simp [FrozenDecoder.bytes,ByteArray.size]
    rw [byteCount] at low
    have all := mapped rows
    refine ⟨by omega,?_,?_,valid⟩
    · simpa only [List.length_range] using all.length_eq.symm
    · intro i
      obtain ⟨r,m,seen⟩ := collects all i.val (List.mem_range.mpr i.isLt)
      obtain ⟨p,_,h⟩ := Option.bind_eq_some_iff.mp seen
      unfold FrozenDecoder.read at h
      rw [List.getElem?_eq_getElem i.isLt] at h
      change some (Reading.mk (b.rows.get i) _ _ p) = some r at h
      cases h
      exact (valid _ m).1
  · cases test

/-- Anchor levels use 16-bit query counts. The separately hashed
recursive headers in PcsFrames use 32-bit counts on the same plan. -/
def levelBits (id level height cols blowup count : ℕ) : List Bool :=
  u32 id ++ byte level ++ byte height ++ byte cols ++ byte blowup ++
    byte 6 ++ List.ofFn (fun j : Fin 16 => count.testBit j.val)

structure Anchor where
  root : Digest
  raw : Digest
  exponent : Fin (2^32)
  src : ℕ
  first : ℕ

/-- The anchor digest hashes the payload without the outer wire header. -/
def payload (s : Source) (a : Anchor) :=
  List.ofFn a.root ++ List.ofFn a.raw ++ u64 s.rows ++ u64 s.k ++ u32 s.low ++
    u32 a.exponent.val ++ byte s.digits ++ byte 4 ++
    levelBits a.src 0 a.first 18 1 1500 ++ levelBits (a.src+1) 1 4 14 2 1000 ++
    levelBits (a.src+2) 2 4 10 2 1000 ++ levelBits (a.src+3) 3 4 6 2 1000

theorem payload_length (s : Source) (a : Anchor) : (payload s a).length = 8*198 := by
  simp only [payload,levelBits,List.length_append,byte,u64,u32,List.length_ofFn]

structure Recorded (s : Source) (a : Anchor) (db : History) (r : Request) (b : Bytes) where
  context : Context
  linked : b.context.val = body context
  count : r.count = context.rows.length
  registered : b.anchor.val = payload s a
  previous : Digest
  link : Digest
  k : ℕ
  u : Digest
  v : Digest
  first : r.context.val = (message previous k "joint-context" u).wire
  second : r.claims.val = (message link (k+1) "joint-claims" v).wire
  header : (b.context,u) ∈ db
  frame : (b.frame,v) ∈ db
  anchor : (b.anchor,context.anchor) ∈ db
  inputs : List.Forall₂ (fun addr g => (addr,g.input) ∈ db) b.rows context.rows

variable {a : Anchor} {r : Request}

theorem panel (height : 1024 ≤ s.rows) (width : 4096 ≤ s.k)
    (n : 31 ≤ r.count) (p : Recorded s a db r b) (read : cohort s b = some xs) :
    OrdinaryCalls.Panel db r b := by
  have bound := canonical p.context p.first p.second p.linked p.count
    p.header p.frame p.anchor p.inputs
  obtain ⟨len,_,input,_⟩ := consumed read
  refine ⟨bound,⟨_,p.linked⟩,?_,?_,n,s.rows,height,?_⟩
  · rw [p.registered,payload_length]
    decide
  · intro i
    rw [input]
    omega
  · rwa [bound.size] at len

private theorem allPanels {bs : List Bytes} {groups : List (List Reading)}
    (height : 1024 ≤ s.rows) (width : 4096 ≤ s.k)
    (n : ∀ r ∈ rs, 31 ≤ r.count)
    (seen : List.Forall₂ (fun r b => Nonempty (Recorded s a db r b)) rs bs)
    (decoded : List.Forall₂ (fun b ys => cohort s b = some ys) bs groups) :
    List.Forall₂ (OrdinaryCalls.Panel db) rs bs ∧
    groups.flatten.length = (rs.map Request.count).sum := by
  induction seen generalizing groups with
  | nil => cases decoded; exact ⟨.nil,rfl⟩
  | @cons r b rs bs h _ ih =>
    obtain ⟨p⟩ := h
    cases decoded with
    | cons read reads =>
      obtain ⟨all,len⟩ := ih (fun i m => n i (List.mem_cons_of_mem _ m)) reads
      exact ⟨.cons (panel height width (n _ List.mem_cons_self) p read) all,by
        rw [List.flatten_cons,List.length_append,(consumed read).2.1,p.inputs.length_eq,
          ← p.count,len,List.map_cons,List.sum_cons]⟩

/-- All 160 cohorts on exactly the schedule read from this prefix. -/
theorem panels {bs : List Bytes} {groups : List (List Reading)}
    (height : 1024 ≤ s.rows) (width : 4096 ≤ s.k)
    (start : check past = some (rs,last))
    (seen : List.Forall₂ (fun r b => Nonempty (Recorded s a db r b)) rs bs)
    (decoded : List.Forall₂ (fun b ys => cohort s b = some ys) bs groups) :
    List.Forall₂ (OrdinaryCalls.Panel db) rs bs ∧
    bs.length = 160 ∧ groups.flatten.length = 5115 := by
  obtain ⟨all,len⟩ := allPanels height width (fun r m => (lengths start r m).1) seen decoded
  obtain ⟨_,cnt,rows,_⟩ := JointPrefix.frozen
  rw [← layout start,List.length_map,seen.length_eq] at cnt
  exact ⟨all,cnt,by rw [len,layout start,rows]⟩

open ReceiptLog (Received ProductBytes report)
open FrozenDecoder (table)

def sourceIds (anchors : Fin 336 → Anchor) : IndexedParser.SourceId :=
  fun i => (anchors i).src

/-- The root, source sequence and first height in the suffix are
those hashed in each cohort's canonical anchor payload. -/
theorem receive {src : Fin 336 → Source} {anchors : Fin 336 → Anchor}
    {tile : Fin 336} {raw : List Bool} {bs : List Bytes}
    {groups : List (List Reading)} {p q r u : SuffixWire.Plan}
    (height : 1024 ≤ (src tile).rows) (width : 4096 ≤ (src tile).k)
    (start : past ⊆ db) (head : check past = some (rs,last))
    (seen : List.Forall₂ (fun r b => Nonempty (Recorded (src tile) (anchors tile) db r b)) rs bs)
    (decode : List.Forall₂ (fun b ys => cohort (src tile) b = some ys) bs groups)
    (products : ProductBytes (table (src tile) groups.flatten) (src tile).rows last raw)
    (members : (report products).log ⊆ db)
    (suffix : SuffixWire.Body p q r u)
    (read : (SuffixWire.body p q r u).read products.tail = some suffix)
    (ok : Functional db → ¬ AuthenticatedGraph.Alias db →
      LinkedSuffix.Checked db db (anchors tile).src (anchors tile).first (anchors tile).root
        (report products).initial (report products).digest (report products).seq suffix) :
    Nonempty (Received src (sourceIds anchors) db tile groups.flatten raw) :=
  let checks := panels height width head seen decode
  ⟨⟨past,start,rs,last,head,bs,checks.1,groups,decode,rfl,checks.2.2,products,
    members,p,q,r,u,suffix,read,(anchors tile).first,(anchors tile).root,ok⟩⟩

end
end CanonicalPanels
