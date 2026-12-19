# espeak-fallback

## SUMMARY
eSpeak-NG has voices for Burmese (`my`) and Malay (`ms`). It has none for Dzongkha or Tibetan. The upstream docs/languages.md lists 136 languages and accents, with no Tibetan or Dzongkha row. The only `bo`/`dz` files in the repository tree are phoneme sound samples, not languages. A 2022 issue asking for Tibetan (#1234) was closed and folded into the open catch-all request #1396; nobody has implemented it.

Burmese is a sparse, unmaintained work in progress. Lwin Moe added it on 2015-11-10 under the commit message "Added Burmese (work in progress)". The last rules change was on 2017-11-20. The dictionary is small:
- my_list: 83 lines, of which 11 are entries (only the numbers 0-10).
- my_rules: 227 lines, 153 of them rules, in 64 letter groups.

Tones are only partly handled. The phoneme table (ph_myanmar, 779 lines) defines 4 tones (low, high, creaky, checked) and about 50 rhyme vowels. The rules file uses none of those rhyme phonemes and puts tone digits on only about 10 rules. It treats the creaky-tone mark ့ and the asat mark ် as pauses, and maps the medial ြ to "r". In 2018 the maintainer wrote that Burmese text "is still garbled" and that my_rules "needs serious improvements"; that issue (#117) is still open. Three Burmese pull requests in 2022 were closed without being merged.

Malay has more data behind it but has not changed since it was written. The files carry "Last updated: 14 October 2010, Jason Ong":
- ms_list: 784 lines, 703 entries.
- ms_rules: 233 lines, 152 rules.

Malay has no phoneme table of its own; it uses the Indonesian one (`phonemes id`), so the voice has an Indonesian accent. I found no published intelligibility test of upstream eSpeak Burmese or Malay. The closest proxies:
- An Indonesian test from 2011 (10 native listeners, semantically unpredictable sentences): eSpeak got 60.95% of words and 20.29% of sentences right. The native-voice IndoTTS got 62.38% and 24.00%.
- A 2015 Malay study found that eSpeak-based Malay still carried Indonesian and English pronunciation.

The general literature says intelligibility depends on how well each system's rules are tuned, not on whether it is formant or neural. In a 355-listener English test (Syrdal 2012), the better formant system was statistically equivalent to a unit-selection system at most rates. In Cohn and Zellou (2020), neural voices were less intelligible than concatenative ones in noise. So my expectation, which I have not measured, is that eSpeak Malay is usable but robotic, and eSpeak Burmese is likely poor.

Measured locally [measured, x86 i7-11800H, 1 thread, eSpeak-NG 1.52.0]:
- Real-time factor: 0.00315 for ms and 0.00267 for my.
- First audio: 0.0356 s.
- Peak memory: 36-37 MB.
- Speech length is close to MMS on the same 10 sentences: 78.1 s vs 82.2 s for ms, and 100.4 s vs 113.6 s for my.
- On emulated Cortex-A76 the output was bit-identical to x86.

The repository has no listening notes on the eSpeak voices; it only calls them a "robotic last-resort fallback". The nearest open tool for Dzongkha is Esukhia/bophono (MIT), which converts Tibetan-script words to Standard Tibetan (Lhasa) IPA. I found no Dzongkha mode in it. Dzongkha speech systems exist from DIT/NECTEC (HTS, 2008-2010) and from CST, but none is released openly; the CST web demo is marked "All Rights Reserved".

## DATASETS

## FINDINGS
- [F] eSpeak-NG lists Burmese (sit/my) and Malay (poz/ms); no Tibetan or Dzongkha row; total 136 languages and accents :: my: yes; ms: yes; bo/dz: no :: https://raw.githubusercontent.com/espeak-ng/espeak-ng/master/docs/languages.md
- [F] No Tibetan or Dzongkha language files exist in the espeak-ng tree; lang/sit contains only cmn, cmn-Latn-pinyin, hak, my, yue, yue-Latn-jyutping. Files named bo/dz_pzd are phoneme sound samples, not languages :: 0 Tibetan/Dzongkha language files :: https://api.github.com/repos/espeak-ng/espeak-ng/git/trees/master?recursive=1
- [F] Burmese voice file names a maintainer and sets no other options :: maintainer Min Maung :: https://raw.githubusercontent.com/espeak-ng/espeak-ng/master/espeak-ng-data/lang/sit/my
- [F] Burmese was added in Nov 2015 as work in progress; the last change to my_rules was 2017-11-20 :: added 2015-11-10; last rules change 2017-11-20; 12 commits to my_rules :: https://api.github.com/repos/espeak-ng/espeak-ng/commits?path=dictsource/my_rules
- [F] Burmese dictionary size (master) :: my_list 83 lines (11 non-comment entries: numbers _0.._10); my_rules 227 lines (153 non-comment rule lines, 64 .group blocks) :: https://raw.githubusercontent.com/espeak-ng/espeak-ng/master/dictsource/my_rules
- [F] Burmese tone handling: ph_myanmar defines 4 tones and ~50 rhyme vowels with tone-dependent lengths, but my_rules references none of the a01-a50 rhyme phonemes and uses tone digits in only about 10 rules. ့ (creaky marker) and ် (asat) are mapped to a pause '_|', း to tone '2', ြ to 'r', and ာ has two context-free rules ('ts' and 'e') :: 4 tone phonemes defined; 0 rhyme phonemes used by rules :: https://raw.githubusercontent.com/espeak-ng/espeak-ng/master/phsource/ph_myanmar
- [s] A copy of the Burmese phoneme file says its tones were taken from the Vietnamese definitions ::  :: https://chromium.googlesource.com/chromiumos/third_party/espeak-ng/+/cd20ac3b30963450080f20b0dbd1cc8767fa6a1d/phsource/ph_burmese
- [F] A maintainer says Burmese output is garbled; issue still open :: issue #117 open since 2016-05-20 :: https://github.com/espeak-ng/espeak-ng/issues/117
- [F] Three 2022 Burmese pull requests were closed without being merged :: #1174, #1301, #1361 merged=false :: https://api.github.com/repos/espeak-ng/espeak-ng/pulls/1361
- [F] Malay uses the Indonesian phoneme table and has not been updated since 2010 :: phonemes id; last updated 2010-10-14 :: https://raw.githubusercontent.com/espeak-ng/espeak-ng/master/espeak-ng-data/lang/poz/ms
- [F] In 2022 the ms phoneme table was formally mapped to the Indonesian rules (PR merged) :: PR #1225 merged 2022-06-28 :: https://github.com/espeak-ng/espeak-ng/pull/1225
- [F] Malay dictionary size (master); entered git only via the 1.47.03c import of 2013-03-26 :: ms_list 784 lines (703 non-comment); ms_rules 233 lines (152 non-comment, 27 groups). For comparison id_list 151 and id_rules 149 lines :: https://raw.githubusercontent.com/espeak-ng/espeak-ng/master/dictsource/ms_list
- [F] eSpeak-NG is GPL-3.0 licensed; latest GitHub release 1.52.0 :: GPL-3.0; 1.52.0 published 2024-12-12 :: https://api.github.com/repos/espeak-ng/espeak-ng
- [F] Tibetan support was requested and closed without implementation; folded into a catch-all language-request issue :: #1234 closed 2022-07-09; listed in open #1396 :: https://github.com/espeak-ng/espeak-ng/issues/1234
- [F] Intelligibility of eSpeak Indonesian (whose phoneme table Malay uses) in a semantically-unpredictable-sentence test with 10 native listeners, 2011 (original eSpeak) :: eSpeak 60.95% words / 20.29% sentences correct; IndoTTS 62.38% / 24.00%; Google Translate TTS 44.49% / 8.00% :: http://asnugroho.net/papers/icacsis2011-aziza.pdf
- [F] eSpeak-based Malay synthesis still carried Indonesian and English pronunciation; an improved research variant was preferred by 85% of 12 native listeners (word list, A/B preference only, not upstream) :: 12 listeners; 85% vs 15% :: https://ukm.my/apjitm/public/assets/article/2015/0402/02.pdf
- [F] General: in a 355-listener English test, intelligibility depended on the specific system rather than the technology; the better formant system matched a unit-selection system at most rates :: mean normalized edit distance: formant F1 .536, F2 .480; unit selection U1 .430, U2 .332; time-compressed human .347 :: https://www.isca-archive.org/interspeech_2012/syrdal12_interspeech.pdf
- [F] General: neural TTS was less intelligible in noise than concatenative TTS built from the same speakers (AWS Polly), though rated more natural ::  :: https://interspeech2020.org/uploadfile/pdf/Tue-1-7-3.pdf
- [F] Picovoice's TTS benchmark gives no quality, MOS or WER figures for eSpeak-NG or Piper; it states only a memory threshold :: < 45 MB (threshold, not measured) :: https://picovoice.ai/docs/benchmark/tts/
- [F] Local [measured]: eSpeak ms on x86, 1 thread, 10 sentences :: RTF 0.00315; first audio 0.0356 s; peak memory 36.4 MB; 78.1 s of audio (MMS zlm on the same text: 82.2 s, RTF 0.736, peak memory 617.6 MB) :: D:\gemma-translator\edge_s2st\results\tts\tts_speed.json
- [F] Local [measured]: eSpeak my on x86, 1 thread, 10 sentences :: RTF 0.00267; first audio 0.0355 s; peak memory 37.2 MB; 100.4 s of audio (MMS mya: 113.6 s, RTF 0.650, peak memory 636.1 MB) :: D:\gemma-translator\edge_s2st\results\tts\tts_speed.json
- [F] Local REPORT summary row for eSpeak voices :: 9 voices (no Dzongkha); RTF 0.003-0.004; first audio 0.03-0.04 s :: D:\gemma-translator\edge_s2st\REPORT.md
- [F] Local [derived/projected]: using eSpeak for my and ms reduces the load of all 10 voices :: 7 Piper + MMS dz still about 1.5-1.7 proxy cores = 3.5-6.8 Pi cores :: D:\gemma-translator\edge_s2st\REPORT.md
- [F] Local [measured, functional only]: eSpeak output under QEMU Cortex-A76 emulation is bit-identical to x86 for all 9 voices (no timing) :: 9/9 OK, bit-identical; ms test clip 3.299 s, my 2.856 s :: D:\gemma-translator\edge_s2st\arm\NOTES.md
- [F] Local coverage: no eSpeak voice for Dzongkha; ms and my are available. MMS dz/my already use eSpeak en-us to speak Latin-script names :: dzo_Tibt available=false; zsm_Latn ms true; mya_Mymr my true; Latin letters spoken by the eSpeak fallback in FLORES refs: dzo 31, mya 1804 (NLLB outputs: 855 dzo, 1497 mya per NOTES) :: D:\gemma-translator\edge_s2st\tts\coverage.json
- [F] Local: no listening test of any eSpeak voice exists in the repository; the research notes call it a robotic last resort ::  :: D:\gemma-translator\edge_s2st\research\tts_langs.md
- [F] Open rule-based Tibetan-script to IPA library exists for Standard Tibetan (not Dzongkha) :: Esukhia/bophono, MIT licence, last push 2026-11-14 :: https://github.com/Esukhia/bophono
- [F] epitran (G2P library) has maps for Burmese, Malay and Indonesian but none for Tibetan or Dzongkha :: mya-Mymr, msa-Latn, ind-Latn present; no bod/dzo :: https://api.github.com/repos/dmort27/epitran/git/trees/master?recursive=1
- [F] CST Dzongkha TTS web demo uses a Griffin-Lim vocoder, notes limited data, and is All Rights Reserved; no download or offline release ::  :: https://nlp.cst.edu.bt/tts/
- [s] Bhutanese DIT and Thailand's NECTEC built an HMM/HTS Dzongkha TTS (2008, phase II 2010) with a syllable pronunciation dictionary; I found no licence or public release ::  :: https://tech.gov.bt/sites/default/files/2010_HLT_TR_DzongkhaTTS-II.pdf
- [F] A 2015 CST paper built Dzongkha TTS with HTK; the article page gives no data size, no evaluation figures and no release ::  :: https://publication.cst.edu.bt/index.php/zm/article/view/100
- [s] Festival (X11-type licence) could host a hand-built Dzongkha/Tibetan rule voice, but none was found ::  :: https://www.cstr.ed.ac.uk/projects/festival/

## UNREACHABLE
['https://core.ac.uk/download/386152274.pdf (2021 Dzongkha Festival/Festvox TTS paper): HTTP 403', 'GitHub code search API (api.github.com/search/code): 401, requires authentication', 'WebFetch could not parse PDFs (ukm.my Salikin & Tiun 2015, Syrdal 2012, Cohn & Zellou 2020); worked around by downloading them with curl and extracting text with pdftotext', 'tech.gov.bt DIT/NECTEC Dzongkha TTS PDFs: not opened, seen only as search snippets', "chromium.googlesource.com copy of ph_burmese (the 'tones taken from Vietnamese' comment): not opened, seen only as a search snippet"]
## OPEN
['No measured intelligibility exists for upstream eSpeak-NG `my` or `ms` (no paper, issue or listening note found, and none in this repo). It could be measured offline with an ASR round-trip (character error rate of eSpeak vs MMS on the same FLORES sentences), plus a native-speaker check.', 'How bad is Burmese in practice? The rule file suggests systematic errors (ြ read as r, creaky mark ့ read as a pause, most rhyme/tone phonemes unused). Rendering a few FLORES lines with `espeak-ng -v my -x` would show the phoneme strings; this was not run here because heavy local work was disallowed and no native judgement is available.', 'Malay output uses Indonesian phonemes, so expect an Indonesian accent and e pepet/taling errors. Whether Malay listeners find it acceptable is unverified.', 'The eSpeak timing numbers come from x86. Cortex-A76 numbers were functional only (QEMU, no timing). eSpeak should still be far faster than real time on the Cubie A7Z [projected], but this is not measured.', 'Dzongkha: is a Dzongkha (rather than Lhasa) pronunciation scheme available? bophono is Standard Tibetan only; the Roman Dzongkha rules (Dzongkha Development Commission, 1991) describe pronunciation, but I found no code implementing them.', 'eSpeak-NG is GPL-3.0. Shipping it inside a commercial product is allowed, but source-distribution obligations apply. This is not legal advice.']

## VERIFIER OVERALL
The report is accurate on substance, and I could re-check almost all of it against primary sources: the espeak-ng raw files, the GitHub API, the papers (downloaded and run through pdftotext) and the local result files. All the measured local numbers match tts_speed.json, REPORT.md and the ARM results exactly. The literature quotes and figures also match: Aziza 2011, the UKM 2015 study, Syrdal 2012, Cohn and Zellou 2020, and Picovoice.

Errors to fix:
1. Rule counts are inflated by .group header lines. my_rules has about 89 rules in 64 groups, not 153; ms_rules has 125 rules in 27 groups, not 152.
2. Tone digits appear on about 17 Burmese rules, not about 10.
3. Issue #1234 was opened 2022-07-09 and closed 2022-09-24, not closed on 2022-07-09.
4. 'Malay has not changed since it was written' is true only of ms_list and ms_rules. The voice file was edited in 2021 and the phonemetable mapping in 2022.

Upgrades: two items the report marked as snippets are now fetched and confirmed, the Chromium ph_burmese 'tones taken from vietnamese' comment and the Festival X11 licence. The DIT/NECTEC Dzongkha HTS system and the 2021 Festival paper are still unverifiable because both hosts returned 403.

Important omissions:
- Piper itself depends on espeak-ng phonemization. A Piper Burmese or Dzongkha voice would need Piper's character ('text') phoneme mode, or it would inherit the broken eSpeak rules or lack them entirely.
- An MBROLA Malay diphone voice (mb-ma1) exists, but its licence bars use in sold products.
- The Burmese G2P dictionary myG2P exists, but it is CC BY-NC-SA.

None of this overturns the conclusions: no eSpeak voice exists for Dzongkha, Burmese is likely poor, and Malay is usable but Indonesian-accented. No intelligibility measurement exists for upstream eSpeak my or ms.

## NON-CONFIRMED VERDICTS
- CORRECTED: Burmese dictionary size: my_list 83 lines / 11 entries; my_rules 227 lines / '153 rules' in 64 groups -> my_list: 83 lines, 11 non-comment entries (confirmed). my_rules: 227 lines, 153 non-comment lines = 64 .group headers + 89 rule lines. So there are about 89 rules, not 153. | The summary's '153 of them rules, in 64 letter groups' counts the .group header lines as rules. Malay has the same problem: ms_rules has 233 lines and 152 non-comment lines, which are 27 .group headers plus 125 rule lines. | https://raw.githubusercontent.com/espeak-ng/espeak-ng/master/dictsource/my_rules and my_list (fetched with curl, counted with grep/wc)
- CORRECTED: Burmese tone handling: ph_myanmar defines 4 tones and ~50 rhyme vowels; my_rules uses none of the a01-a50 rhyme phonemes and puts tone digits on only about 10 rules; ့ and ် map to '_|', း to '2', ြ to 'r', ာ to 'ts' / 'e' -> 4 tone phonemes (1 low, 2 high, 3 creaky, 4 checked) and 53 'phoneme aNN' rhyme definitions in ph_myanmar (779 lines). my_rules references 0 aNN phonemes. Tone digits appear on about 17 rule lines (e3, ke3, i1, u3, u1, au2, o1, o3, on4, aun4, ...), not about 10. The mappings ့→_|, ်→_|, း→2, ြ→r and ာ→ts/e are confirmed. | The qualitative conclusion holds: tone and rhyme coverage is sparse. Only the count of tone-marked rules is understated. | https://raw.githubusercontent.com/espeak-ng/espeak-ng/master/phsource/ph_myanmar ; .../dictsource/my_rules (fetched)
- CORRECTED: Malay uses the Indonesian phoneme table; last updated 14 October 2010 (Jason Ong); 'has not changed since it was written' -> The 'phonemes id' line and the 2010 'Last updated' header are confirmed, and ms_list/ms_rules have only the two 2013-03-26 import commits. But the voice file lang/poz/ms was last touched on 2021-03-08 (code cleanup), and the phonemetable mapping was edited in 2022 (PR #1225). The rules and dictionary are unchanged since the import; the files as a whole are not. | The voice file also holds a 'Peninsula Malaysia' replace rule ('saya'→'saye') that is commented out, so even that small Malaysian feature is disabled. | https://raw.githubusercontent.com/espeak-ng/espeak-ng/master/espeak-ng-data/lang/poz/ms ; https://api.github.com/repos/espeak-ng/espeak-ng/commits?path=espeak-ng-data/lang/poz/ms (fetched)
- CORRECTED: Tibetan request #1234 closed 2022-07-09 and folded into open #1396 -> #1234 ('Tibetan support') was opened on 2022-07-09 and closed on 2022-09-24 with state_reason 'completed'. #1396 was opened the same day, 2022-09-24, is still open, and lists '#1234 Tibetan support'. | The 'are there some Tibetan speakers...' reply came from Giovani93, a commenter rather than a maintainer. The maintainer (valdisvi) only pointed to the contribution guide. The search API finds no Dzongkha or Malay issues in the repository. | https://api.github.com/repos/espeak-ng/espeak-ng/issues/1234, /comments, /issues/1396 (fetched)
- UNVERIFIABLE: DIT/NECTEC HTS Dzongkha TTS (2008, phase II 2010); no licence or public release ->  | Search snippets support the existence of 'Pioneering Dzongkha Text-to-Speech Synthesis' (Sherpa et al., DIT + NECTEC, HTS, syllable pronunciation dictionary). A seminar snippet reports a subjective score of about 3.5/5 and robotic output. The primary PDFs could not be opened. | https://tech.gov.bt/sites/default/files/2010_HLT_TR_DzongkhaTTS-II.pdf (HTTP 403 via curl); WebSearch snippets only
- CORRECTED: Festival X11-type licence permits commercial use; 2021 Dzongkha Festival/Festvox paper exists -> The licence is confirmed by fetching: 'distributed under an X11-type licence allowing unrestricted commercial and non-commercial use alike'. The 2021 Dzongkha Festival paper is still unverifiable because core.ac.uk returned 403 again. | The report marked the licence as fetched=false. I have now fetched it. | https://www.cstr.ed.ac.uk/projects/festival/ (WebFetch); https://core.ac.uk/download/386152274.pdf (403)

(confirmed: 26 / 32)

## MISSED
- Piper derives its phonemes from espeak-ng by default (phoneme_type 'espeak'). A fine-tuned or newly trained Piper voice for Burmese would therefore inherit the garbled eSpeak `my` rules. Dzongkha has no eSpeak voice at all. Piper's preprocessor offers phoneme_type 'text' ('Phonemes come from text itself'), meaning character input. For my and dz this is the likely route, and the choice affects the fine-tune-versus-scratch decision, because the existing checkpoints are espeak-phoneme based. | https://raw.githubusercontent.com/rhasspy/piper/master/src/python/piper_train/preprocess.py | fetched True
- The maintained Piper successor, OHF-Voice/piper1-gpl, is GPL-3.0 (last push 2026-12-17), the same licence situation as eSpeak-NG. | https://api.github.com/repos/OHF-Voice/piper1-gpl | fetched True
- eSpeak-NG ships an MBROLA Malay voice definition, mb-ma1 ('malay-mbrola-1', female, phonemes id). It uses the MBROLA ma1 diphone database by Kow Weng Onn (MIMOS), a more natural-sounding Malay fallback than formant `ms`. The licence allows use only with the MBROLA program, and the voice 'may not be sold or incorporated into any product which is sold without prior permission' of the voice author, so it is not commercially clean. There is also an Indonesian mb-id1. | https://raw.githubusercontent.com/numediart/MBROLA-voices/master/LICENSE.md | fetched True
- myG2P, a Burmese grapheme-to-phoneme dictionary (Ye Kyaw Thu; built from the Myanmar Language Commission dictionary for NICT VoiceTra; v2.0 released 2021-02-15), is licensed CC BY-NC-SA 4.0. It could seed a better G2P or eSpeak `my_list`, but its non-commercial licence matters. | https://raw.githubusercontent.com/ye-kyaw-thu/myG2P/master/README.md | fetched True
- A search of the espeak-ng issues shows earlier Myanmar work, which suggests the Burmese voice had brief activity in 2017 and none merged since: #203 'myanmar phoneme added' (2017), #334 'Configuration cleanup for Myanmar' (2017) and #335 'Digit 7 spelled wrong' (2017). There are no Malay or Dzongkha issues at all. | https://api.github.com/search/issues?q=repo:espeak-ng/espeak-ng+Myanmar+in:title | fetched True
- eSpeak-NG renders at 22,050 Hz, while the MMS voices run at 16 kHz. Swapping engines changes the node's output sample rate. | D:\gemma-translator\edge_s2st\results\tts\tts_speed.json | fetched True

## VERIFIER UNREACHABLE
['https://tech.gov.bt/sites/default/files/2010_HLT_TR_DzongkhaTTS-II.pdf: HTTP 403 via curl', 'https://tech.gov.bt/sites/default/files/OCOCOSDA2008_final.pdf: not opened (same host returned 403); seen only as a search result', 'https://core.ac.uk/download/386152274.pdf (2021 Dzongkha Festival/Festvox paper): HTTP 403 via curl', 'WebFetch could not parse http://asnugroho.net/papers/icacsis2011-aziza.pdf (binary PDF); I downloaded it with curl and extracted it with pdftotext instead']
