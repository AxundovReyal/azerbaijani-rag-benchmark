"""Builds tests/fixtures/articles.jsonl: a tiny Azerbaijani corpus for offline tests."""
import json
from pathlib import Path

ARTICLES = {
    "Bakı": "Bakı Azərbaycan Respublikasının paytaxtı və ən böyük şəhəridir. Şəhər Xəzər dənizinin qərb "
            "sahilində, Abşeron yarımadasının cənub hissəsində yerləşir. Bakı Qafqaz regionunun ən böyük "
            "şəhəri hesab olunur. Şəhərin tarixi mərkəzi olan İçərişəhər qala divarları ilə əhatə olunub. "
            "İçərişəhər, Şirvanşahlar sarayı və Qız qalası ilə birlikdə 2000-ci ildə UNESCO-nun Ümumdünya "
            "irs siyahısına daxil edilib. Bakı neft sənayesinin qədim mərkəzlərindən biridir və XIX əsrin "
            "sonunda dünyada çıxarılan neftin təxminən yarısı burada hasil edilirdi.\n"
            "Bakı metropoliteni 1967-ci ildə istifadəyə verilib. Metro şəhərin əsas ictimai nəqliyyat "
            "vasitələrindən biridir və hər gün yüz minlərlə sərnişin daşıyır. Şəhərdə həmçinin Bakı Ağ "
            "Şəhər, Dənizkənarı Milli Park və Alov qüllələri kimi müasir məkanlar var.",
    "Xəzər dənizi": "Xəzər dənizi dünyanın ən böyük qapalı su hövzəsidir. Dənizin sahillərində Azərbaycan, "
                    "Rusiya, Qazaxıstan, Türkmənistan və İran yerləşir. Xəzər dənizinin səviyyəsi dünya "
                    "okeanının səviyyəsindən təxminən iyirmi səkkiz metr aşağıdır. Dənizə tökülən ən böyük "
                    "çay Volqa çayıdır. Xəzər dənizi nərə balıqları və qara kürü ilə məşhurdur.\n"
                    "Dənizin şimal hissəsi dayazdır, cənub hissəsi isə daha dərindir. Xəzər dənizinin "
                    "dibində zəngin neft və təbii qaz yataqları var. Azərbaycanın Neft Daşları yatağı "
                    "dənizdə yerləşən ilk neft platformalarından biri hesab olunur.",
    "Nizami Gəncəvi": "Nizami Gəncəvi XII əsrdə yaşamış böyük Azərbaycan şairidir. Şair Gəncə şəhərində "
                      "doğulub və ömrünün böyük hissəsini orada keçirib. Onun ən məşhur əsəri beş poemadan "
                      "ibarət Xəmsə adlanır. Xəmsəyə Sirlər xəzinəsi, Xosrov və Şirin, Leyli və Məcnun, "
                      "Yeddi gözəl və İsgəndərnamə poemaları daxildir.\n"
                      "Nizaminin əsərləri fars dilində yazılıb və Şərq poeziyasına böyük təsir göstərib. "
                      "Gəncə şəhərində şairin şərəfinə məqbərə ucaldılıb. Bakıda Nizami adına Azərbaycan "
                      "Ədəbiyyatı Muzeyi fəaliyyət göstərir və şəhərin mərkəzində şairin heykəli var.",
    "Qobustan": "Qobustan Milli Parkı Bakıdan təxminən altmış kilometr cənub-qərbdə yerləşir. Park qayaüstü "
                "təsvirləri ilə məşhurdur. Burada altı mindən çox qayaüstü rəsm aşkar edilib. Rəsmlərdə "
                "insanlar, heyvanlar, ov səhnələri və qayıqlar təsvir olunub. Qobustan 2007-ci ildə UNESCO-nun "
                "Ümumdünya irs siyahısına daxil edilib.\n"
                "Parkın ərazisində palçıq vulkanları da var. Azərbaycan palçıq vulkanlarının sayına görə dünyada "
                "ilk yerlərdən birini tutur. Qobustanda həmçinin qaval daş adlanan və vurulanda səs çıxaran "
                "məşhur daş var.",
    "Şəki": "Şəki Azərbaycanın şimal-qərbində, Böyük Qafqaz dağlarının ətəyində yerləşən qədim şəhərdir. "
            "Şəhərin ən məşhur abidəsi Şəki xanlarının sarayıdır. Saray XVIII əsrdə tikilib və rəngli şüşə "
            "pəncərələri, yəni şəbəkələri ilə tanınır. Şəbəkə mismar və yapışqan işlədilmədən taxta "
            "hissələrin birləşdirilməsi ilə hazırlanır.\n"
            "Şəki ipəkçilik və halvası ilə də məşhurdur. Şəki halvası düyü unu, şəkər və fındıqdan hazırlanır. "
            "2019-cu ildə Şəkinin tarixi mərkəzi və Xan sarayı UNESCO-nun Ümumdünya irs siyahısına daxil edilib.",
    "Novruz": "Novruz bayramı yazın gəlişini və təbiətin oyanmasını simvolizə edən qədim bayramdır. Bayram "
              "mart ayında, gecə ilə gündüzün bərabərləşdiyi vaxt qeyd olunur. Novruzdan əvvəlki dörd çərşənbə "
              "Su, Od, Yel və Torpaq çərşənbələri adlanır. Bayram süfrəsində səməni, şəkərbura, paxlava və "
              "qoğal olur.\n"
              "Novruz bayramında tonqal yandırılır, insanlar tonqalın üstündən tullanır və bir-birini təbrik "
              "edir. Uşaqlar qapılara papaq ataraq pay yığırlar. Novruz 2009-cu ildə UNESCO-nun Bəşəriyyətin "
              "qeyri-maddi mədəni irsinin təmsilçi siyahısına daxil edilib.",
}

if __name__ == "__main__":
    out = Path(__file__).with_name("articles.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for i, (t, txt) in enumerate(ARTICLES.items()):
            f.write(json.dumps({"doc_id": str(i), "title": t, "text": txt}, ensure_ascii=False) + "\n")
    print("wrote", out)
