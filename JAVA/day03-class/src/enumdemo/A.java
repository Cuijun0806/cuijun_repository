package enumdemo;
//枚举类：只能创建有限个对象
public enum A {
    //第一行罗列枚举对象的名称，本质上是常量
    A1(1,"a1"),
    A2(2,"a2"),
    A3(3,"a3");
    //第二行：枚举对象的属性
    private int a;
    private String b;
    A(){
    }
    //构造器私有，外部不能创建对象
    private A(int a,String b){
        this.a = a;
        this.b = b;
    }
    //第三行：枚举对象的方法
    public int getA(){
        return a;
    }
    public String getB(){
        return b;
    }

}
