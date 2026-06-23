// Karakter sayacı
const yorumInput = document.getElementById('yorumInput');
const charCount  = document.getElementById('charCount');

yorumInput.addEventListener('input', () => {
  charCount.textContent = yorumInput.value.length;
});

// Enter + Ctrl ile analiz et
yorumInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && e.ctrlKey) analiz();
});

async function analiz() {
  const yorum = yorumInput.value.trim();
  const btn   = document.getElementById('analyzeBtn');

  // Hata/sonuç temizle
  document.getElementById('hataMsg').style.display = 'none';
  document.getElementById('sonuclarSection').style.display = 'none';

  if (!yorum) {
    gosterHata('Lütfen analiz edilecek bir yorum girin.');
    return;
  }

  if (yorum.split(' ').length < 3) {
    gosterHata('Daha anlamlı bir analiz için en az 3 kelime girin.');
    return;
  }

  // Loading
  btn.disabled = true;
  document.getElementById('loadingSpinner').style.display = 'flex';

  try {
    const response = await fetch('/tahmin', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ yorum })
    });

    const veri = await response.json();

    if (!response.ok) {
      gosterHata(veri.hata || 'Sunucudan hata döndü.');
      return;
    }

    gosterSonuclar(veri);

  } catch (err) {
    gosterHata('Sunucuya bağlanılamadı. Flask uygulamasının çalıştığından emin olun.');
  } finally {
    btn.disabled = false;
    document.getElementById('loadingSpinner').style.display = 'none';
  }
}

function gosterSonuclar(veri) {
  const section = document.getElementById('sonuclarSection');
  section.style.display = 'block';

  // SVM
  guncelleSonucKart(
    'svmCard', 'svmVerdict', 'svmSub', 'svmGuven', 'svmBar',
    veri.svm
  );

  // Naive Bayes
  guncelleSonucKart(
    'nbCard', 'nbVerdict', 'nbSub', 'nbGuven', 'nbBar',
    veri.nb
  );

  // Genel karar (oy çokluğu)
  const sahteCount = [veri.svm.sahte, veri.nb.sahte].filter(Boolean).length;
  const genelSahte = sahteCount >= 1; // en az 1 model sahte diyorsa

  const finalDiv  = document.getElementById('finalVerdict');
  const finalIcon = document.getElementById('finalIcon');
  const finalRes  = document.getElementById('finalResult');

  finalDiv.classList.remove('is-sahte', 'is-gercek');
  finalDiv.classList.add(genelSahte ? 'is-sahte' : 'is-gercek');
  finalIcon.textContent = genelSahte ? '⚠' : '✓';
  finalRes.textContent  = genelSahte
    ? 'Bu yorum büyük ihtimalle SAHTE'
    : 'Bu yorum büyük ihtimalle GERÇEK';

  // Scroll
  section.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function guncelleSonucKart(cardId, verdictId, subId, guvenId, barId, sonuc) {
  const card    = document.getElementById(cardId);
  const verdict = document.getElementById(verdictId);
  const guvenEl = document.getElementById(guvenId);
  const bar     = document.getElementById(barId);

  card.classList.remove('is-sahte', 'is-gercek');
  card.classList.add(sonuc.sahte ? 'is-sahte' : 'is-gercek');
  verdict.textContent = sonuc.etiket;
  guvenEl.textContent = `%${sonuc.guven}`;

  // Bar animasyonu
  setTimeout(() => {
    bar.style.width = sonuc.guven + '%';
  }, 100);
}

function gosterHata(msg) {
  const el = document.getElementById('hataMsg');
  el.textContent = '⚠ ' + msg;
  el.style.display = 'block';
}
