package abstractdemo;
//抽象类:不能new对象，但可以作为引用创建子类对象
public abstract class A {
    //抽象方法，有抽象方法一定是抽象类
    //子类继承抽象类必须重写抽象方法，不然也是抽象类
    public abstract void method();

}
