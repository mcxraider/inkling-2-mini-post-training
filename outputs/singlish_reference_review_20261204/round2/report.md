# Round 2: Singlish benchmark editorial review

All 92 human labels processed: **73 resolved pairs and 19 replacements**. Line 8 includes “we gg already” in both source and reference, per the chat clarification. No unresolved questions remain.

**600 records remain.** The 110 prior confident fixes are retained alongside the 398 prior keep decisions. The published original and prior review artifacts are unchanged.

## Replacements

Every replacement comes from an unused row of the original pinned SEAT source CSV. Its bytes match the original manifest source checksum. All three subagents independently reviewed the 19 candidate pairs; the final wording was rechecked after minor edits.

| Original file line | Removed ID | New source ID | English | Final Singlish |
|---|---|---|---|---|
| 21 | seat_en2sg_0093 | seat_en2sg_0017 | Oh dear, my in-car camera is broken; I need to get it fixed. | Aiyah, my in-car camera spoil already, need to go fix. |
| 57 | seat_en2sg_0180 | seat_en2sg_0029 | Hey, do you have any good books to recommend? | Eh, you got any good books to recommend anot? |
| 62 | seat_en2sg_0187 | seat_en2sg_0088 | Hey, shall we go to karaoke later? | Eh, later we go karaoke, can? |
| 71 | seat_en2sg_0208 | seat_en2sg_0003 | change for you already | Change for you liao. |
| 153 | seat_en2sg_0404 | seat_en2sg_0022 | you sure can or not | You sure can bo? |
| 258 | seat_en2sg_0680 | seat_en2sg_0024 | I going for dinner now | I going for dinner now. |
| 313 | seat_en2sg_0837 | seat_en2sg_0041 | I think I walk there | I think I walk there. |
| 333 | seat_en2sg_0895 | seat_en2sg_0019 | how you find out | How you find out ah? |
| 336 | seat_en2sg_0904 | seat_en2sg_0081 | let's go classes together | Let's go classes together leh. |
| 349 | seat_en2sg_0932 | seat_en2sg_0128 | Hey, are you free to text later? | Eh, later you free to text or not? |
| 426 | seat_en2sg_1148 | seat_en2sg_0230 | Yep I replied him already | Yep, I replied him le. |
| 429 | seat_en2sg_1154 | seat_en2sg_0148 | I think I need to work overtime tonight, there are too many things to settle. | I think I need to OT tonight, too many things to settle. |
| 441 | seat_en2sg_1179 | seat_en2sg_0131 | just show student ID can already | Just show student ID can liao. |
| 451 | seat_en2sg_1216 | seat_en2sg_0172 | Hey, do you wear a helmet when biking? | Eh, you wear helmet when biking anot? |
| 547 | seat_en2sg_1479 | seat_en2sg_0278 | Are you free to vacuum the house later? | Later you free to vacuum the house? |
| 563 | seat_en2sg_1516 | seat_en2sg_0056 | I lost money | I lose money liao. |
| 565 | seat_en2sg_1520 | seat_en2sg_0494 | Turn right can already | Turn right can liao. |
| 586 | seat_en2sg_1568 | seat_en2sg_0599 | Hard to come up with name | Hard to come up with a name. |
| 593 | seat_en2sg_1592 | seat_en2sg_0130 | meet where | Meet where ah? |

## Regrading and interpretation

The 73 resolved pairs and 19 replacement pairs have editorial scores for meaning fidelity, naturalness, register, and fluency in `review.applied.jsonl`. Earlier unchanged decisions were carried forward rather than assigned invented fresh scores. Candidate-review files preserve disagreements and earlier wording; `replacements.final.grades.jsonl` grades the exact final variants.

All replacements passed the final editorial review, with no remaining meaning questions. Routine updates were kept light; a few unnecessary particles and compressed spellings were removed. Ordinary English and particle-free phrasing remain acceptable under the user’s guidelines.

Explicit user-approved forms were retained, including `wogay` at original line 263, even though that stylized spelling received a lower fluency/naturalness grade. This is a recorded editorial style concern, not an unresolved meaning question.

## Provenance and validation

- 600 rows, unique sample IDs and source row indexes; no deleted ID remains and no replacement reuses a source row from the original selection.
- Exact source/reference alignment in all 600 rendered prompts.
- Updated English length metadata and bins after source corrections. Replacements preserve the deleted rows’ original length bins; human source edits change the overall distribution, so original and revised counts are both recorded in the manifest.
- No newly introduced case-insensitive source duplicates. An existing capitalization-only duplicate remains at original lines 43 and 516.
- Published original manifest checksums still pass; user-edited questions preserved byte-for-byte as a snapshot.
- Source CSV download only; no inference, provider judge, training, or cloud run. No pipeline code changed.

## Delivery

`samples.corrected.jsonl` and `prompts.corrected.jsonl` form the complete corrected editorial draft. `review.applied.jsonl` records the old pair, final pair, original CSV pair, rationale, and available grades for every file slot. `human_labels.applied.jsonl` preserves the exact human answers and their interpretation.

This folder is a reviewed editorial dataset, not a published runtime release. Publishing it for API/Modal evaluation must use a new eval-set root and release with aligned language manifests, top-level manifest, config identity and benchmark checksum inventory. The active original benchmark has not been switched.

## Applied human labels

### Original line 3 — seat_en2sg_0007

- English: Huh I thought u treating her the drink
- Singlish: Huh I thought u treating her the drink sia
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 4 — seat_en2sg_0011

- English: Booked out already; the long weekend has started.
- Singlish: Book out already, long weekend liao.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 6 — seat_en2sg_0015

- English: Lunch invitation for 1.
- Singlish: Lunch jio at 1.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 8 — seat_en2sg_0031

- English: If Sunday cannot trampoline park then we gg already
- Singlish: If Sunday cannot trampoline park then we gg already
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 10 — seat_en2sg_0034

- English: Never mind
- Singlish: Never mind lah
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 14 — seat_en2sg_0049

- English: I in bali
- Singlish: I in Bali leh
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 23 — seat_en2sg_0096

- English: But can't play pool for very long.
- Singlish: But cannot play pool for very long leh.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 28 — seat_en2sg_0114

- English: When you're leaving I go with you lor, easier
- Singlish: When you leaving, I go with you lor, easier.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 36 — seat_en2sg_0135

- English: Lunch invitation for now.
- Singlish: Lunch jio now.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 41 — seat_en2sg_0143

- English: Later all my grades lousy then SU everything
- Singlish: Later all cui den all SU
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 49 — seat_en2sg_0159

- English: Your master leh (your mentor/teacher)
- Singlish: Your sifu leh
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 61 — seat_en2sg_0185

- English: If not, will be late sia
- Singlish: If not, will be late sia.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 75 — seat_en2sg_0213

- English: Lol what ITE, fuck
- Singlish: Lol what ITE knn
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 85 — seat_en2sg_0238

- English: What 'oh yeah'?
- Singlish: Simi oh ya
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 99 — seat_en2sg_0268

- English: So I had no choice, came again lor
- Singlish: So I lan lan come again lor
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 100 — seat_en2sg_0272

- English: In case I don't get there early enough for your buka puasa (breaking of fast)
- Singlish: In case I don't get there early enough for your buka puasa
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 119 — seat_en2sg_0309

- English: Miss us already?
- Singlish: Miss us liao?
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 140 — seat_en2sg_0360

- English: But damn tired lah, crazy
- Singlish: But tired until siao lah.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 144 — seat_en2sg_0367

- English: You're good lah
- Singlish: U good lah
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 146 — seat_en2sg_0370

- English: I bought it also never used
- Singlish: I buy already also never use lah.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 148 — seat_en2sg_0382

- English: Take a picture, let me see the condition
- Singlish: Take picture, let me see the condition leh.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 157 — seat_en2sg_0411

- English: I see you're always writing at the coffee shop, you're very focused, aren't you?
- Singlish: I see you always writing at the kopitiam, very focused hor?
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 166 — seat_en2sg_0423

- English: Don't want hahah don't sue me, my pants will drop
- Singlish: Mai lai ah hahah, don't sue me leh, my pants will drop.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 170 — seat_en2sg_0435

- English: Like the one where you must find people of a certain characteristic and form a line, that kind
- Singlish: Like the one where you must find people with a certain characteristic and line up, that kind.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 174 — seat_en2sg_0452

- English: That one from novice men is crazy
- Singlish: Siao that one from novice men
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 180 — seat_en2sg_0474

- English: Eh, can we not go in the morning already
- Singlish: Eh, can we don't go in the morning already?
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 191 — seat_en2sg_0496

- English: Because you can make it on Thursday mah.
- Singlish: U thurs can mah
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 200 — seat_en2sg_0532

- English: Eh guys, let's go on an overseas trip
- Singlish: Eh guys, let's go overseas lah.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 208 — seat_en2sg_0558

- English: Because it was 12am already, I slept already
- Singlish: 12am already mah, I sleep liao.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 216 — seat_en2sg_0572

- English: Why you want to clear basket in semester 1
- Singlish: Why you want to clear basket in sem 1 sia?
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 217 — seat_en2sg_0573

- English: I heard it's not bad
- Singlish: I heard not bad leh
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 224 — seat_en2sg_0589

- English: But a bit more expensive than the Osaka mainland one.
- Singlish: But a bit more ex than the Osaka mainland one.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 231 — seat_en2sg_0613

- English: If I can, then I'll meet you there.
- Singlish: If I can I meet you there loh
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 238 — seat_en2sg_0629

- English: Northpoint, but like I never see it there already
- Singlish: Northpoint, but like I never see it there liao leh.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 263 — seat_en2sg_0690

- English: If I finish my operation then I'll come ok.
- Singlish: If I finish my op then I'll come wogay
- Editorial scores (meaning / naturalness / register / fluency): 5 / 3 / 4 / 3

### Original line 278 — seat_en2sg_0733

- English: We go coffeeshop and eat zi char
- Singlish: we go coffeeshop and eat zi char la
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 282 — seat_en2sg_0740

- English: 1700 book out.
- Singlish: 1700 book out leh
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 287 — seat_en2sg_0754

- English: Really?
- Singlish: Really meh?
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 288 — seat_en2sg_0760

- English: The other day's one was lousy, like a practice session.
- Singlish: the other day one cmi macam practice session
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 311 — seat_en2sg_0834

- English: I book out at 7
- Singlish: I book out at 7 sia
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 317 — seat_en2sg_0848

- English: Next time they'll knock you down
- Singlish: Next time they knock you down liao
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 324 — seat_en2sg_0867

- English: Safe flight, don't anyhow mess around overseas.
- Singlish: Safe Flight dun luan luan lai oversea
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 331 — seat_en2sg_0888

- English: I already said to keep it quiet
- Singlish: I already say keep this quiet leh.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 343 — seat_en2sg_0919

- English: If it's not convenient, there are supermarkets near my house
- Singlish: If not convenient, my house nearby got supermarkets.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 344 — seat_en2sg_0920

- English: Hey, make sure you all drink water, you must be so thirsty from playing
- Singlish: Eh, make sure you all drink water, play until so thirsty.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 363 — seat_en2sg_0956

- English: So tiring
- Singlish: Shag sia
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 377 — seat_en2sg_1010

- English: He invited us for tomorrow at 11am
- Singlish: He jio us for tomorrow 11am.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 389 — seat_en2sg_1042

- English: I think just put prelude
- Singlish: I think just put prelude bah
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 402 — seat_en2sg_1070

- English: Why not go fancy?
- Singlish: Why not go atas?
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 415 — seat_en2sg_1109

- English: Don't be like that
- Singlish: Don't liddat leh.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 425 — seat_en2sg_1145

- English: Like, he should just mind his own damn business
- Singlish: like mind his damn business ah
- Editorial scores (meaning / naturalness / register / fluency): 4 / 4 / 5 / 4

### Original line 427 — seat_en2sg_1150

- English: So happy until I could wear my eyeliner to sleep tonight lol
- Singlish: happy until can wear eyeliner to sleep tonight liao lel
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 4

### Original line 428 — seat_en2sg_1151

- English: Hey, have you joined the choir? That's good, it can improve your singing.
- Singlish: Eh, you join the choir already ah? Good leh, can improve your singing.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 436 — seat_en2sg_1168

- English: Dating a pretty girl is stressful, average-looking can already
- Singlish: Dating a chiobu stressful leh, average one can liao.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 444 — seat_en2sg_1203

- English: So far this is the first time.
- Singlish: So far first time ah
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 455 — seat_en2sg_1225

- English: lmao I gave up at 3am
- Singlish: lmao I gave up at 3am sia
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 457 — seat_en2sg_1234

- English: I did do it leh
- Singlish: i got do lehh
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 4

### Original line 465 — seat_en2sg_1258

- English: At least won't feed until so terrible lah
- Singlish: At least wont feed until so jialat la
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 4

### Original line 468 — seat_en2sg_1266

- English: Oh wait, After Effects cannot hahaha
- Singlish: Oh wait, After Effects buey sai hahaha.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 482 — seat_en2sg_1303

- English: dinner invite with phoebe and me in school
- Singlish: Dinner jio with Phoebe and me in school, anyone?
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 494 — seat_en2sg_1342

- English: Then you saw them and you avoided them ah?
- Singlish: Then you saw them, you siam ah?
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 500 — seat_en2sg_1358

- English: Ok lah, light colour fresh look
- Singlish: Ok la light colour fresh look
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 4

### Original line 502 — seat_en2sg_1361

- English: I like to draw at the coffee shop because there are a lot of interesting things to observe there.
- Singlish: I like to draw at the kopitiam, got a lot of interesting things to see there.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 512 — seat_en2sg_1385

- English: Korean chicken never invite me
- Singlish: Korea chicken bojio
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 4

### Original line 523 — seat_en2sg_1410

- English: This brand of soy sauce is very strong, a little bit is enough.
- Singlish: This brand of soy sauce very power one, use a little bit enough.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 4 / 5 / 5

### Original line 527 — seat_en2sg_1419

- English: Study invite for tomorrow, anyone?
- Singlish: Study jio tomorrow, anyone?
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 529 — seat_en2sg_1422

- English: Only in Singapore, damn
- Singlish: Only in singapore knn
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 4

### Original line 538 — seat_en2sg_1450

- English: Maybe go for coffee Monday late morning
- Singlish: Maybe do kopi Monday late morning
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 552 — seat_en2sg_1493

- English: No lah, I'm lowkey mean actually
- Singlish: No lah, I lowkey mean one.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 557 — seat_en2sg_1502

- English: LOL I missed my 2nd lesson
- Singlish: LOL, I missed my 2nd lesson sia.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 588 — seat_en2sg_1576

- English: Aiya just drink the whole day then guys
- Singlish: Aiya, just drink whole day then, guys.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 589 — seat_en2sg_1578

- English: Walk there, there's this nice remote spot beside the reservoir
- Singlish: Walk there, got this nice ulu spot beside the reservoir.
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5

### Original line 596 — seat_en2sg_1595

- English: We can take away and bring it downstairs to eat too
- Singlish: we can tabao down to eat too
- Editorial scores (meaning / naturalness / register / fluency): 5 / 5 / 5 / 5
